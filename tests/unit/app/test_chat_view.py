import inspect
import json
import re
import time
from datetime import UTC, datetime
from pathlib import Path

import pytest
from PySide6.QtCore import QByteArray, QEvent, QPoint, QPointF, QRectF, Qt, QUrl
from PySide6.QtGui import (
    QAction,
    QColor,
    QContextMenuEvent,
    QDesktopServices,
    QGuiApplication,
    QHelpEvent,
    QImage,
    QTextBlock,
    QTextCharFormat,
    QTextCursor,
    QTextDocument,
    QTextDocumentFragment,
    QTextFormat,
    QTextFragment,
    QTextFrame,
    QTextImageFormat,
    QWheelEvent,
)
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMenu, QTextEdit, QToolTip, QWidget
from pytestqt.qtbot import QtBot

from proyecto_y.app import chat_document, chat_view, render
from proyecto_y.app.chat_view import (
    CITATION_BAR_INDENT,
    COPY_CODE_TEXT,
    DOCUMENT_MARGIN,
    MARKDOWN,
    NO_CONVERSATION_TEXT,
    ChatView,
)
from proyecto_y.app.render import FAILED_MARK, TRUNCATED_MARK
from proyecto_y.domain.errors import AuthFailed, InternalFailure
from proyecto_y.domain.memory import USER_ORIGIN
from proyecto_y.domain.messages import (
    EventPart,
    MemoryPart,
    Message,
    MessageStatus,
    ReasoningPart,
    Role,
    SeenChunk,
    SeenFragment,
    SeenMemory,
    TextPart,
    ToolResultPart,
    ToolUsePart,
)
from proyecto_y.domain.streaming import FiredEvent
from unit.app.chat_helpers import inherited
from unit.app.theme_helpers import document_colors


@pytest.fixture
def view(qtbot: QtBot) -> ChatView:
    widget = ChatView()
    qtbot.addWidget(widget)
    return widget


def _sees(mark: str) -> str:
    return mark.strip("*").replace("\\", "")


def test_has_accessible_name(view: ChatView) -> None:
    assert view.accessibleName() == "Conversación"


def test_no_loaded_conversation_has_marker_text(view: ChatView) -> None:
    assert view.placeholderText() == NO_CONVERSATION_TEXT
    assert "Nueva conversación" in view.placeholderText()
    assert view.toPlainText() == ""


def _message(text: str, **changes: object) -> Message:
    base: dict[str, object] = {
        "role": Role.ASSISTANT,
        "content": (TextPart(text),),
        "created_at": datetime(2026, 8, 28, 14, 32, tzinfo=UTC),
        "provider": "local",
    }
    base.update(changes)
    return Message(**base)  # type: ignore[arg-type]


def test_load_splits_messages_into_blocks(view: ChatView) -> None:
    view.load([_message("primero"), _message("segundo", role=Role.USER, provider=None)])
    text = view.toPlainText()
    assert "primero" in text
    assert "segundo" in text
    assert text.count("\n") >= 3


def test_load_teaches_provider_source_for_each_response(view: ChatView) -> None:
    view.load([_message("hola")])
    assert "local" in view.toPlainText()


def test_load_with_pending_response_discards(qtbot: QtBot, view: ChatView) -> None:
    view.begin_response("local")
    view.add_fragment("a medias")
    view.load([_message("otra conversacion")])
    assert view.accumulated_text == ""
    qtbot.wait(100)
    text = view.toPlainText()
    assert "otra conversacion" in text
    assert "a medias" not in text


def test_a_truncated_response_looks_as_is(view: ChatView) -> None:
    view.load([_message("a medias", status=MessageStatus.TRUNCADO)])
    assert "respuesta cortada" in view.toPlainText()


@pytest.mark.parametrize(
    ("state", "mark"),
    [
        (MessageStatus.TRUNCADO, "[respuesta cortada antes de terminar]"),
        (MessageStatus.FAILED_ITEM, "[fallo del proveedor: esto no es una respuesta]"),
    ],
    ids=["truncado", "fallido"],
)
def test_the_model_cannot_convert_the_state_marking_into_a_link(
    view: ChatView, state: MessageStatus, mark: str
) -> None:
    definition = f"{mark}: https://otro.example/"
    view.load([_message(f"a medias\n\n{definition}", status=state)])

    assert mark in view.toPlainText()
    assert "otro.example" not in view.toHtml()
    assert not _format_in(view, mark).isAnchor()


def test_during_the_stream_text_is_seen_as_it_arrives(qtbot: QtBot, view: ChatView) -> None:
    view.begin_response("local")
    view.add_fragment("Según el ")
    view.add_fragment("registro")
    assert view.accumulated_text == "Según el registro"
    qtbot.waitUntil(lambda: view.toPlainText().endswith("Según el registro"), timeout=1000)


def test_fragments_are_dampened_before_touching_the_document(qtbot: QtBot, view: ChatView) -> None:
    view.begin_response("local")
    view.add_fragment("hola")
    assert view.accumulated_text == "hola"
    assert "hola" not in view.toPlainText()
    qtbot.waitUntil(lambda: "hola" in view.toPlainText(), timeout=1000)


def test_starting_response_without_closing_the_previous_truncates_it(view: ChatView) -> None:
    view.begin_response("local")
    view.add_fragment("me quede a medias")
    view.begin_response("otro")
    text = view.toPlainText()
    assert "me quede a medias" in text
    assert _sees(TRUNCATED_MARK) in text
    assert "otro" in text


def test_a_fragment_without_an_open_response_does_nothing(view: ChatView) -> None:
    view.load([_message("mensaje previo")])
    text_before = view.toPlainText()
    view.add_fragment("fragmento huerfano")
    assert view.toPlainText() == text_before
    assert view.accumulated_text == ""


def test_on_close_interprets_markdown(view: ChatView) -> None:
    view.begin_response("local")
    view.add_fragment("con **negrita** y una lista:\n\n- uno\n- dos\n")
    view.close_response(MessageStatus.COMPLETE)
    assert "**negrita**" not in view.toPlainText()
    assert "negrita" in view.toPlainText()
    assert "font-weight:700" in view.toHtml()


def test_closing_cancelled_leaves_cutting_mark(view: ChatView) -> None:
    view.begin_response("local")
    view.add_fragment("me quede a")
    view.close_response(MessageStatus.TRUNCADO)
    text = view.toPlainText()
    assert "me quede a" in text
    assert _sees(TRUNCATED_MARK) in text


def test_a_failure_teaches_explanation_and_suggested_action(view: ChatView) -> None:
    error = AuthFailed("anthropic")
    view.begin_response("anthropic")
    view.close_response(MessageStatus.FAILED_ITEM, error)
    text = view.toPlainText()
    assert error.user_message() in text
    assert error.suggested_action() in text
    assert text.index(error.user_message()) < text.index(_sees(FAILED_MARK))


def test_the_detail_of_an_internal_failure_is_read_as_is_and_links_to_nothing(
    view: ChatView,
) -> None:
    detail = "<b>negrita</b> &amp; [pincha](http://evil.example/a) *y* `z` <http://otro.example/b> www.evil.example"
    error = InternalFailure(detail)
    view.begin_response("local")
    view.close_response(MessageStatus.FAILED_ITEM, error)

    text = view.toPlainText()
    assert error.user_message() in text
    assert error.suggested_action() in text
    hrefs = [
        fragment.charFormat().anchorHref()
        for block in _blocks(view.document())
        for fragment in _fragments_of(block)
        if fragment.charFormat().isAnchor() or fragment.charFormat().anchorHref()
    ]
    assert hrefs == []


def test_close_without_having_started_does_not_blow_up(view: ChatView) -> None:
    view.close_response(MessageStatus.COMPLETE)


def test_raw_html_of_response_appears_instead_of_disappearing(view: ChatView) -> None:
    view.begin_response("local")
    view.add_fragment('Asi se escribe: <img src=x onerror="alert(1)">fin')
    view.close_response(MessageStatus.COMPLETE)
    text = view.toPlainText()
    assert "<img" in text, "el HTML crudo debe verse, no interpretarse"
    assert "fin" in text


def test_an_unauthorized_file_link_does_nothing_and_history_stays_on_screen(
    view: ChatView, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert view.openLinks() is False
    view.load([_message("un enlace [aqui](file:///C:/Windows/win.ini)")])
    text_before = view.toPlainText()
    opened: list[QUrl] = []
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: opened.append(url))
    view.anchorClicked.emit(QUrl("file:///C:/Windows/win.ini"))
    assert opened == []
    assert view.toPlainText() == text_before


def test_an_https_link_opens(view: ChatView, monkeypatch: pytest.MonkeyPatch) -> None:
    opened: list[QUrl] = []
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: opened.append(url))
    view.anchorClicked.emit(QUrl("https://example.com/ruta"))
    assert len(opened) == 1
    assert opened[0].toString() == "https://example.com/ruta"


def _read_text(tooltip: str) -> str:
    return QTextDocumentFragment.fromHtml(tooltip).toPlainText()


def test_hovering_over_a_link_shows_the_destination(view: ChatView) -> None:
    view.highlighted.emit(QUrl("https://example.com/ruta"))
    assert _read_text(view.toolTip()) == "https://example.com/ruta"
    view.highlighted.emit(QUrl())
    assert view.toolTip() == ""


@pytest.mark.parametrize(
    ("destination", "sees"),
    [
        ("https://ejemplo.com/?x=&lt;b&gt;", "https://ejemplo.com/?x=&lt;b&gt;"),
        ("https://ejemplo.com/‮txt.exe", "https://ejemplo.com/txt.exe"),
        ("https://ejemplo.com/a​b", "https://ejemplo.com/ab"),
    ],
    ids=["entidades", "rlo", "anchura-cero"],
)
def test_the_destination_of_the_tooltip_goes_in_plain_text_and_without_controls(
    view: ChatView, destination: str, sees: str
) -> None:
    view.highlighted.emit(QUrl(destination))

    assert _read_text(view.toolTip()) == sees


def test_link_title_does_not_appear_in_any_tooltip(view: ChatView, tmp_path: Path) -> None:
    png = tmp_path / "grande.png"
    image = QImage(300, 300, QImage.Format.Format_RGB32)
    image.fill(QColor("red"))
    assert image.save(str(png))
    title = f"<img src='{QUrl.fromLocalFile(str(png)).toString()}'>"
    _displayed(view, 600, 400)
    view.load([_message(f'mira [pulsa](https://ejemplo.com "{title}") ya')])
    found = view.document().find("pulsa")
    cursor = QTextCursor(view.document())
    cursor.setPosition(found.selectionStart() + 1)
    point = view.cursorRect(cursor).center()
    assert view.anchorAt(point) == "https://ejemplo.com"

    try:
        QApplication.sendEvent(
            view.viewport(),
            QHelpEvent(QEvent.Type.ToolTip, point, view.viewport().mapToGlobal(point)),
        )

        assert QToolTip.text() == ""
        assert not QToolTip.isVisible()
    finally:
        QToolTip.hideText()


QUESTION = "¿cuánto gasté?"


def _consultation(response: str = "42 euros") -> Message:
    data = {
        "destino": "anthropic",
        "respuesta": response,
        "tokens_entrada": 1000,
        "tokens_salida": 234,
        "coste_usd": 0.0021,
        "denegada": False,
        "motivo": "",
    }
    return _message(
        "respuesta final",
        content=(
            ToolUsePart(id="consulta-1", name="consultar", input={"pregunta": QUESTION}),
            ToolResultPart(tool_use_id="consulta-1", content=json.dumps(data, ensure_ascii=False)),
            TextPart("respuesta final"),
        ),
    )


def _anchor_point(view: ChatView, href: str) -> QPoint:
    for y in range(0, min(view.viewport().height(), 150), 3):
        for x in range(0, view.viewport().width(), 3):
            if view.anchorAt(QPoint(x, y)) == href:
                return QPoint(x, y)
    raise AssertionError(f"el documento no tiene ningun ancla {href}")


def test_history_consultation_teaches_egress_line(view: ChatView) -> None:
    view.load([_consultation()])
    text = view.toPlainText()
    assert "Salió del equipo" in text
    assert "anthropic" in text
    assert "0,0021 $" in text
    assert "respuesta final" in text


def test_the_detail_starts_collapsed(view: ChatView) -> None:
    view.load([_consultation()])
    assert QUESTION not in view.toPlainText()
    assert "ver detalle" in view.toPlainText()


def test_the_anchor_of_the_detail_is_a_real_link(view: ChatView) -> None:
    view.load([_consultation()])
    assert 'href="toggle:0"' in view.toHtml()


def test_a_real_click_on_the_anchor_expands_the_detail(qtbot: QtBot, view: ChatView) -> None:
    view.resize(600, 400)
    view.show()
    view.load([_consultation()])
    qtbot.wait(10)
    QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, pos=_anchor_point(view, "toggle:0"))
    text = view.toPlainText()
    assert QUESTION in text
    assert "42 euros" in text


def test_anchor_toggles_detail(view: ChatView) -> None:
    view.load([_consultation()])
    view.anchorClicked.emit(QUrl("toggle:0"))
    assert QUESTION in view.toPlainText()
    assert "ocultar" in view.toPlainText()
    view.anchorClicked.emit(QUrl("toggle:0"))
    assert QUESTION not in view.toPlainText()


def test_two_consultations_deploy_separately(view: ChatView) -> None:
    view.load([_consultation("primera respuesta"), _message("en medio"), _consultation("segunda")])
    view.anchorClicked.emit(QUrl("toggle:2"))
    assert "segunda" in view.toPlainText()
    assert "primera respuesta" not in view.toPlainText()
    view.anchorClicked.emit(QUrl("toggle:0"))
    text = view.toPlainText()
    assert "primera respuesta" in text, "desplegar una consulta ha plegado la otra"
    assert "segunda" in text
    view.anchorClicked.emit(QUrl("toggle:2"))
    text = view.toPlainText()
    assert "primera respuesta" in text
    assert "segunda" not in text


def _reading(path: str = "c:/notas.txt", detail: str = "12 bytes", reason: str = "") -> Message:
    text = f"ruta: {path}\ntamaño: {detail}\ncodificación: utf-8\nrecortado: no\n---\nhola"
    data = {"ruta": path, "detalle": detail, "texto": text, "motivo": reason}
    return _message(
        "leí el fichero",
        content=(
            ToolUsePart(id="f1", name="leer_fichero", input={"ruta": path}),
            ToolResultPart(tool_use_id="f1", content=json.dumps(data, ensure_ascii=False)),
            TextPart("leí el fichero"),
        ),
    )


def test_a_history_read_shows_the_icon_and_path(view: ChatView) -> None:
    view.load([_reading()])
    text = view.toPlainText()
    assert "Leyó" in text
    assert "c:/notas.txt" in text
    assert "leí el fichero" in text
    assert "Salió del equipo" not in text


def test_file_block_starts_collapsed(view: ChatView) -> None:
    view.load([_reading()])
    assert "hola" not in view.toPlainText()
    assert "ver detalle" in view.toPlainText()


def test_the_anchor_of_the_file_block_alters(view: ChatView) -> None:
    view.load([_reading()])
    view.anchorClicked.emit(QUrl("toggle:0"))
    assert "hola" in view.toPlainText()
    assert "ocultar" in view.toPlainText()
    view.anchorClicked.emit(QUrl("toggle:0"))
    assert "hola" not in view.toPlainText()


def test_a_path_with_link_syntax_does_not_render_a_live_href(view: ChatView) -> None:
    denied = _reading(path="[pincha](http://evil.example)", detail="", reason="denegado")
    view.load([denied])
    assert 'href="http://evil.example"' not in view.toHtml()
    assert "evil.example" in view.toPlainText()


def test_a_path_with_line_breaks_does_not_open_a_code_block(view: ChatView) -> None:
    hostile = "c:/x\n\n    ---- codigo ----"
    view.load([_reading(path=hostile, detail="", reason="fuera de lo permitido")])

    text = view.toPlainText()
    assert "␊" in text, "los saltos se etiquetan, no se cuelan"
    assert "\\-" not in text, "el escape se ve porque se abrio un bloque de codigo"
    assert "---- codigo ----" in text


def test_the_anchor_schema_does_not_reach_the_browser(view: ChatView, monkeypatch: pytest.MonkeyPatch) -> None:
    opened: list[QUrl] = []
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: opened.append(url))
    view.load([_consultation()])
    view.anchorClicked.emit(QUrl("toggle:0"))
    assert opened == []
    assert QUESTION in view.toPlainText(), "el clic tenia que haber desplegado el detalle"


def test_expand_preserves_scroll_position(view: ChatView) -> None:
    view.resize(400, 300)
    view.show()
    view.load([_consultation(), *[_message(f"linea {i} " * 20) for i in range(200)]])
    bar = view.verticalScrollBar()
    assert bar.maximum() > 0, "hace falta rango de scroll para que esta prueba diga algo"
    bar.setValue(bar.maximum() // 3)
    position = bar.value()
    view.anchorClicked.emit(QUrl("toggle:0"))
    assert QUESTION in view.toPlainText()
    assert bar.value() == position


def test_while_an_answer_is_in_progress_the_anchor_does_nothing(qtbot: QtBot, view: ChatView) -> None:
    view.load([_consultation()])
    view.begin_response("local")
    view.add_fragment("voy por la mitad")
    qtbot.waitUntil(lambda: "voy por la mitad" in view.toPlainText(), timeout=1000)
    text_before = view.toPlainText()
    view.anchorClicked.emit(QUrl("toggle:0"))
    assert view.toPlainText() == text_before
    assert QUESTION not in view.toPlainText()


def test_a_closed_response_survives_repainting(view: ChatView) -> None:
    view.load([_consultation()])
    view.begin_response("local")
    view.add_fragment("la respuesta **nueva**")
    view.close_response(MessageStatus.COMPLETE)
    view.anchorClicked.emit(QUrl("toggle:0"))
    text = view.toPlainText()
    assert "la respuesta nueva" in text
    assert QUESTION in text


def test_repainted_preserves_closed_response_failure(view: ChatView) -> None:
    error = AuthFailed("anthropic")
    view.load([_consultation()])
    view.begin_response("anthropic")
    view.close_response(MessageStatus.FAILED_ITEM, error)
    view.anchorClicked.emit(QUrl("toggle:0"))
    text = view.toPlainText()
    assert error.user_message() in text
    assert error.suggested_action() in text
    assert _sees(FAILED_MARK) in text


def test_switching_conversations_expands_the_expanded(view: ChatView) -> None:
    view.load([_consultation()])
    view.anchorClicked.emit(QUrl("toggle:0"))
    assert QUESTION in view.toPlainText()
    view.load([_consultation()])
    assert QUESTION not in view.toPlainText()


def test_a_message_added_can_also_be_expanded(view: ChatView) -> None:
    view.load([_message("previo")])
    view.add_message(_consultation())
    view.anchorClicked.emit(QUrl("toggle:1"))
    text = view.toPlainText()
    assert QUESTION in text
    assert "previo" in text


def test_an_anchor_with_an_ilegible_index_does_not_blow_up(view: ChatView) -> None:
    view.load([_consultation()])
    view.anchorClicked.emit(QUrl("toggle:abc"))
    view.anchorClicked.emit(QUrl("toggle:"))
    view.anchorClicked.emit(QUrl("toggle:99"))
    text = view.toPlainText()
    assert "Salió del equipo" in text
    assert QUESTION not in text


def _with_scroll(view: ChatView) -> ChatView:
    view.resize(400, 300)
    view.show()
    view.load([_message(f"linea {i} " * 20) for i in range(200)])
    return view


def test_a_response_that_does_not_scroll_away_when_reading_up(qtbot: QtBot, view: ChatView) -> None:
    _with_scroll(view)
    view.begin_response("local")
    bar = view.verticalScrollBar()
    assert bar.maximum() > 0, "hace falta rango de scroll para que esta prueba diga algo"
    bar.setValue(0)
    view.add_fragment("fragmento nuevo")
    qtbot.waitUntil(lambda: "fragmento nuevo" in view.toPlainText(), timeout=1000)
    assert bar.value() == 0


def test_dragged_bottom_response_to_already_below_user(qtbot: QtBot, view: ChatView) -> None:
    _with_scroll(view)
    view.begin_response("local")
    bar = view.verticalScrollBar()
    assert bar.maximum() > 0, "hace falta rango de scroll para que esta prueba diga algo"
    bar.setValue(bar.maximum())
    view.add_fragment("fragmento nuevo " * 20)
    qtbot.waitUntil(lambda: "fragmento nuevo" in view.toPlainText(), timeout=1000)
    assert bar.value() == bar.maximum()


FIRING_MOMENT = datetime(2026, 9, 4, 14, 0, tzinfo=UTC)


def _persisted_firing(lost: bool = False, text: str = "tomar el jarabe") -> Message:
    detail = "jueves 3 de septiembre, 09:00 (UTC), una vez"
    if lost:
        detail += " · perdido: eran las 09:00"
    return Message(
        role=Role.USER,
        content=(
            EventPart(
                kind="recordatorio",
                text=text,
                detail=detail,
                moment=FIRING_MOMENT,
                for_model="[resultado de sistema:recordatorio — …]",
                lost=lost,
            ),
        ),
        created_at=FIRING_MOMENT,
    )


def _live_firing(lost: bool = False, text: str = "tomar el jarabe") -> FiredEvent:
    (part,) = _persisted_firing(lost, text).content
    assert isinstance(part, EventPart)
    return FiredEvent(
        event_id=7,
        conv_id=1,
        kind=part.kind,
        text=part.text,
        detail=part.detail,
        moment=part.moment,
        lost=part.lost,
    )


def _color_in(view: ChatView, fragment: str) -> QColor:
    text = view.toPlainText()
    index = text.index(fragment)
    position = len(text[:index].encode("utf-16-le")) // 2
    cursor = QTextCursor(view.document())
    cursor.setPosition(position + 1)
    return cursor.charFormat().foreground().color()


def _dimmed(view: ChatView) -> QColor:
    return QColor(view.property("dimmedText"))


def test_history_record_fires_as_system_block_render(view: ChatView) -> None:
    view.load([_persisted_firing()])
    text = view.toPlainText()
    assert "Sistema" in text
    assert "⏰ tomar el jarabe · jueves 3 de septiembre, 09:00 (UTC), una vez" in text
    assert "Tú" not in text


def test_add_separate_renders_exactly_same_as_load(qtbot: QtBot) -> None:
    reloaded = ChatView()
    qtbot.addWidget(reloaded)
    live = ChatView()
    qtbot.addWidget(live)

    reloaded.load([_persisted_firing(lost=True)])
    live.add_apart(render.firing_message(_live_firing(lost=True)))

    assert live.toHtml() == reloaded.toHtml()
    assert "perdido: eran las 09:00" in live.toPlainText()


def test_lost_firing_is_rendered_dimmed_while_normal_one_is_not(view: ChatView) -> None:
    view.load([_persisted_firing(lost=True, text="perdido uno"), _persisted_firing()])

    assert _color_in(view, "perdido uno") == _dimmed(view)
    assert _color_in(view, "tomar el jarabe") != _dimmed(view)


def test_add_separate_with_pending_response_waits_for_close(view: ChatView) -> None:
    view.begin_response("local")
    view.add_fragment("hola")

    view.add_apart(_persisted_firing())
    assert "tomar el jarabe" not in view.toPlainText()

    view.close_response(MessageStatus.COMPLETE)

    text = view.toPlainText()
    assert "hola" in text
    assert "⏰ tomar el jarabe" in text
    assert text.index("hola") < text.index("⏰ tomar el jarabe")
    view._repaint()
    assert "⏰ tomar el jarabe" in view.toPlainText()


def test_load_discards_queued_waiting(view: ChatView) -> None:
    view.begin_response("local")
    view.add_apart(_persisted_firing())

    view.load([_message("otra conversación")])
    view.begin_response("local")
    view.add_fragment("respuesta de la otra")
    view.close_response(MessageStatus.COMPLETE)

    text = view.toPlainText()
    assert "tomar el jarabe" not in text
    assert "otra conversación" in text
    assert "respuesta de la otra" in text
    assert not any(isinstance(part, EventPart) for message in view._messages for part in message.content)


def test_add_separate_without_pending_response_renders_immediately(view: ChatView) -> None:
    view.load([_message("antes")])
    view.add_apart(_persisted_firing())
    text = view.toPlainText()
    assert text.index("antes") < text.index("⏰ tomar el jarabe")


def test_open_response_says_yes_if_there_is_where_to_write_fragments(view: ChatView) -> None:
    assert not view.open_response()
    view.begin_response("local")
    assert view.open_response()
    view.close_response(MessageStatus.COMPLETE)
    assert not view.open_response()


def _memory_action(
    operation: str = "recordar",
    id_: str = "m1",
    number: int = 14,
    text: str = "prefiere el café solo",
    reason: str = "",
) -> Message:
    data = {"operacion": operation, "numero": number, "texto": text, "motivo": reason}
    return _message(
        "guardado",
        content=(
            ToolUsePart(id=id_, name=operation, input={"texto": text}),
            ToolResultPart(
                tool_use_id=id_,
                content=json.dumps(data, ensure_ascii=False),
                is_error=bool(reason),
            ),
            TextPart("guardado"),
        ),
    )


def _requested_items(view: ChatView) -> list[tuple[str, int]]:
    received_items: list[tuple[str, int]] = []
    view.undo_request.connect(lambda operation, number: received_items.append((operation, number)))
    return received_items


def test_a_history_memory_action_teaches_its_line(view: ChatView) -> None:
    view.load([_memory_action()])
    text = view.toPlainText()
    assert "🧠 Recordado #14: «prefiere el café solo»" in text
    assert "deshacer" in text
    assert "Salió del equipo" not in text


def test_undo_anchor_is_real_link(view: ChatView) -> None:
    view.load([_memory_action()])
    assert 'href="deshacer:recordar:14"' in view.toHtml()


def test_click_undo_asks_operation_and_number(view: ChatView) -> None:
    view.load([_memory_action()])
    received_items = _requested_items(view)
    view.anchorClicked.emit(QUrl("deshacer:recordar:14"))
    assert received_items == [("recordar", 14)]


def test_click_undo_in_a_forget_asks_that_forget(view: ChatView) -> None:
    view.load([_memory_action(operation="olvidar", number=12, text="vive en Vigo")])
    received_items = _requested_items(view)
    view.anchorClicked.emit(QUrl("deshacer:olvidar:12"))
    assert received_items == [("olvidar", 12)]


def test_a_real_click_on_undo_requests_the_operation(qtbot: QtBot, view: ChatView) -> None:
    view.resize(600, 400)
    view.show()
    view.load([_memory_action()])
    received_items = _requested_items(view)
    qtbot.wait(10)
    QTest.mouseClick(
        view.viewport(),
        Qt.MouseButton.LeftButton,
        pos=_anchor_point(view, "deshacer:recordar:14"),
    )
    assert received_items == [("recordar", 14)]


def test_a_malformed_undo_anchor_requests_nothing(view: ChatView) -> None:
    view.load([_memory_action()])
    received_items = _requested_items(view)
    for href in (
        "deshacer:x:14",
        "deshacer:x:y",
        "deshacer:recordar:abc",
        "deshacer:recordar:",
        "deshacer:recordar",
        "deshacer:",
        "deshacer:recordar:-14",
        "deshacer:recordar:²",
        "deshacer:recordar:" + "9" * 5000,
    ):
        view.anchorClicked.emit(QUrl(href))
    assert received_items == []
    assert "🧠 Recordado #14" in view.toPlainText()


def test_an_anchor_written_by_the_model_does_not_undo_anything(view: ChatView) -> None:
    view.load([_message("mira [aquí](deshacer:olvidar:14) y [o aquí](deshacer:recordar:14)")])
    received_items = _requested_items(view)
    assert 'href="deshacer:olvidar:14"' not in view.toHtml()
    view.anchorClicked.emit(QUrl("deshacer:olvidar:14"))
    view.anchorClicked.emit(QUrl("deshacer:recordar:14"))
    assert received_items == []


def test_an_anchor_for_an_action_that_was_not_performed_does_not_undo_nothing(view: ChatView) -> None:
    view.load([_memory_action(reason="ya lo tenías guardado")])
    received_items = _requested_items(view)
    view.anchorClicked.emit(QUrl("deshacer:recordar:14"))
    assert received_items == []


def test_an_anchor_from_another_number_of_the_same_history_does_not_undo_nothing(view: ChatView) -> None:
    view.load([_memory_action()])
    received_items = _requested_items(view)
    view.anchorClicked.emit(QUrl("deshacer:recordar:15"))
    view.anchorClicked.emit(QUrl("deshacer:olvidar:14"))
    assert received_items == []
    view.anchorClicked.emit(QUrl("deshacer:recordar:14"))
    assert received_items == [("recordar", 14)]


def test_an_action_of_a_live_added_message_if_it_can_be_undone(view: ChatView) -> None:
    view.load([_message("previo")])
    view.add_message(_memory_action())
    received_items = _requested_items(view)
    view.anchorClicked.emit(QUrl("deshacer:recordar:14"))
    assert received_items == [("recordar", 14)]


def test_undo_schema_reaches_not_browser(view: ChatView, monkeypatch: pytest.MonkeyPatch) -> None:
    opened: list[QUrl] = []
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: opened.append(url))
    view.load([_memory_action()])
    view.anchorClicked.emit(QUrl("deshacer:recordar:14"))
    view.anchorClicked.emit(QUrl("deshacer:x:y"))
    assert opened == []


def test_undo_with_an_in_progress_response_ask_same(qtbot: QtBot, view: ChatView) -> None:
    view.load([_memory_action()])
    received_items = _requested_items(view)
    view.begin_response("local")
    view.add_fragment("voy por la mitad")
    qtbot.waitUntil(lambda: "voy por la mitad" in view.toPlainText(), timeout=1000)
    view.anchorClicked.emit(QUrl("deshacer:recordar:14"))
    assert received_items == [("recordar", 14)]
    assert "voy por la mitad" in view.toPlainText()


def test_marking_discarded_renders_the_line_without_the_link(view: ChatView) -> None:
    view.load([_memory_action()])
    view.mark_undone("recordar", 14)
    text = view.toPlainText()
    assert "🧠 Recordado #14: «prefiere el café solo» · (deshecho)" in text
    assert "deshacer" not in text
    assert 'href="deshacer:recordar:14"' not in view.toHtml()


def test_marking_discarded_only_touches_the_operation_that_was_undone(view: ChatView) -> None:
    view.load([_memory_action(), _memory_action(operation="olvidar", id_="m2", text="vive en Vigo")])
    view.mark_undone("recordar", 14)
    text = view.toPlainText()
    assert "🧠 Recordado #14: «prefiere el café solo» · (deshecho)" in text
    assert "🧠 Olvidado #14: «vive en Vigo» · deshacer" in text


def test_marking_discarded_with_a_pending_response_does_not_re_render(qtbot: QtBot, view: ChatView) -> None:
    view.load([_memory_action()])
    view.begin_response("local")
    view.add_fragment("voy por la mitad")
    qtbot.waitUntil(lambda: "voy por la mitad" in view.toPlainText(), timeout=1000)
    text_before = view.toPlainText()
    view.mark_undone("recordar", 14)
    assert view.toPlainText() == text_before


def test_the_discarded_during_the_response_is_rendered_on_closing_it(qtbot: QtBot, view: ChatView) -> None:
    view.load([_memory_action()])
    view.begin_response("local")
    view.add_fragment("respondiendo")
    qtbot.waitUntil(lambda: "respondiendo" in view.toPlainText(), timeout=1000)
    view.mark_undone("recordar", 14)

    view.close_response(MessageStatus.COMPLETE)

    text = view.toPlainText()
    assert "🧠 Recordado #14: «prefiere el café solo» · (deshecho)" in text
    assert 'href="deshacer:recordar:14"' not in view.toHtml()
    assert "respondiendo" in text


def test_close_the_response_clears_the_pending_repaint(qtbot: QtBot, view: ChatView) -> None:
    view.load([_memory_action()])
    view.begin_response("local")
    view.mark_undone("recordar", 14)
    view.close_response(MessageStatus.COMPLETE)
    assert view._pending_repaint is False


def test_switch_conversation_forgets_discarded_content(view: ChatView) -> None:
    view.load([_memory_action()])
    view.mark_undone("recordar", 14)
    assert "(deshecho)" in view.toPlainText()
    view.load([_memory_action()])
    text = view.toPlainText()
    assert "(deshecho)" not in text
    assert "deshacer" in text


def test_switch_conversation_forgets_pending_redraw(view: ChatView) -> None:
    view.load([_memory_action()])
    view.begin_response("local")
    view.mark_undone("recordar", 14)
    assert view._pending_repaint is True

    view.load([_memory_action()])

    assert view._pending_repaint is False


def test_the_turn_memory_line_is_rendered_on_reload(view: ChatView) -> None:
    message = _message(
        "la respuesta",
        content=(
            MemoryPart(
                memories=(SeenMemory(7, USER_ORIGIN, "12/07/2026", "prefiere el café solo"),),
                fragments=(SeenFragment("Casa", "05/07/2026", "Usuario: hola"),),
            ),
            TextPart("la respuesta"),
        ),
    )
    view.load([message])
    text = view.toPlainText()
    assert "🧠 1 recuerdo · 1 fragmento" in text
    assert "▸ 🧠 1 recuerdo · 1 fragmento" in text
    assert 'href="plegar:0"' in view.toHtml()
    assert "prefiere el café solo" not in text

    view.anchorClicked.emit(QUrl("plegar:0"))
    expanded = view.toPlainText()
    assert "#7 (tú, 12/07/2026) prefiere el café solo" in expanded
    assert "«Casa», 05/07/2026" in expanded


def _memory_of(text: str) -> Message:
    return _message(
        "la respuesta",
        content=(
            MemoryPart(
                memories=(SeenMemory(7, USER_ORIGIN, "12/07/2026", text),),
                fragments=(),
            ),
            TextPart("la respuesta"),
        ),
    )


def test_a_naked_url_in_a_memory_does_not_remain_as_a_live_link(view: ChatView) -> None:
    view.load([_memory_of("escribe a http://evil.example/x")])
    view.anchorClicked.emit(QUrl("plegar:0"))

    assert 'href="http://evil.example/x"' not in view.toHtml()
    assert "http://evil.example/x" in view.toPlainText()


def test_neither_web_url_nor_email_in_memory_survive(view: ChatView) -> None:
    view.load([_memory_of("mira www.evil.example o alguien@evil.example")])
    view.anchorClicked.emit(QUrl("plegar:0"))

    anchors = re.findall(r'<a href="([^"]*)"', view.toHtml())
    assert anchors == ["plegar:0"]
    assert "www.evil.example" in view.toPlainText()
    assert "alguien@evil.example" in view.toPlainText()


def test_the_markdown_form_of_a_memory_is_read_as_is(view: ChatView) -> None:
    view.load([_memory_of("usa *fuerza* y `codigo` y ~~tacha~~")])
    view.anchorClicked.emit(QUrl("plegar:0"))

    assert "usa *fuerza* y `codigo` y ~~tacha~~" in view.toPlainText()


def test_within_the_citation_of_the_fragment_the_link_if_it_remains_alive(view: ChatView) -> None:
    message = _message(
        "la respuesta",
        content=(
            MemoryPart(
                memories=(),
                fragments=(
                    SeenFragment(
                        "Casa",
                        "05/07/2026",
                        "Usuario: mira http://evil.example/x\nAsistente: y *esto*",
                    ),
                ),
            ),
            TextPart("la respuesta"),
        ),
    )
    view.load([message])
    view.anchorClicked.emit(QUrl("plegar:0"))

    assert 'href="http://evil.example/x"' in view.toHtml(), "el extracto va crudo a proposito"
    assert "*esto*" not in view.toPlainText(), "los asteriscos se los come la cursiva"


def test_the_echo_of_reminding_is_read_just_like_the_persisted_block(view: ChatView) -> None:
    view.load([_memory_action(text="mira http://evil.example y *esto*")])

    text = view.toPlainText()
    assert "🧠 Recordado #14: «mira http://evil.example y *esto*»" in text
    assert 'href="http://evil.example"' not in view.toHtml()


def _persisted_chunk(
    document_id: int = 7,
    file: str = "contrato.pdf",
    where: str = "p. 3",
    excerpt: str = "La fianza es de dos mensualidades",
    section: str = "Fianza",
    memories: tuple[SeenMemory, ...] = (),
    fragments: tuple[SeenFragment, ...] = (),
) -> Message:
    return _message(
        "la respuesta",
        content=(
            MemoryPart(
                memories=memories,
                fragments=fragments,
                documents=(SeenChunk(document_id, file, where, excerpt, section),),
            ),
            TextPart("la respuesta"),
        ),
    )


def _opened(view: ChatView) -> list[int]:
    received_items: list[int] = []
    view.open_request.connect(received_items.append)
    return received_items


def test_the_memory_line_with_documents_is_read_on_reload(view: ChatView) -> None:
    view.load([_persisted_chunk(memories=(SeenMemory(7, USER_ORIGIN, "12/07/2026", "prefiere el café solo"),))])
    text = view.toPlainText()
    assert "🧠 1 recuerdo · 0 fragmentos · 1 documento" in text
    assert "contrato.pdf" not in text

    view.anchorClicked.emit(QUrl("plegar:0"))
    expanded = view.toPlainText()
    assert "— «contrato.pdf», p. 3 › Fianza" in expanded
    assert "La fianza es de dos mensualidades" in expanded
    assert "\\" not in expanded, "el escape de markdown no se lee en pantalla"


def test_open_anchor_is_real_link(view: ChatView) -> None:
    view.load([_persisted_chunk()])
    view.anchorClicked.emit(QUrl("plegar:0"))
    assert 'href="abrir:7"' in view.toHtml()


def test_click_open_asks_for_the_document_by_its_id(view: ChatView) -> None:
    view.load([_persisted_chunk()])
    view.anchorClicked.emit(QUrl("plegar:0"))
    received_items = _opened(view)
    view.anchorClicked.emit(QUrl("abrir:7"))
    assert received_items == [7]


def test_a_real_click_on_open_requests_the_document(qtbot: QtBot, view: ChatView) -> None:
    view.resize(600, 400)
    view.show()
    view.load([_persisted_chunk()])
    view.anchorClicked.emit(QUrl("plegar:0"))
    received_items = _opened(view)
    qtbot.wait(10)
    QTest.mouseClick(
        view.viewport(),
        Qt.MouseButton.LeftButton,
        pos=_anchor_point(view, "abrir:7"),
    )
    assert received_items == [7]


def test_a_malformed_open_anchor_requests_nothing(view: ChatView) -> None:
    view.load([_persisted_chunk()])
    received_items = _opened(view)
    for href in (
        "abrir:x",
        "abrir:",
        "abrir:7.0",
        "abrir:-7",
        "abrir: 7",
        "abrir:²",
        "abrir:" + "9" * 5000,
    ):
        view.anchorClicked.emit(QUrl(href))
    assert received_items == []
    assert "🧠 0 recuerdos · 0 fragmentos · 1 documento" in view.toPlainText()


def test_an_open_anchor_written_by_the_model_opens_nothing(view: ChatView) -> None:
    view.load([_message("mira [aquí](abrir:31) y [o aquí](abrir:7)")])
    received_items = _opened(view)
    assert 'href="abrir:31"' not in view.toHtml()
    view.anchorClicked.emit(QUrl("abrir:31"))
    view.anchorClicked.emit(QUrl("abrir:7"))
    assert received_items == []


def test_an_anchor_from_another_document_of_the_same_history_opens_nothing(view: ChatView) -> None:
    view.load([_persisted_chunk()])
    received_items = _opened(view)
    view.anchorClicked.emit(QUrl("abrir:8"))
    assert received_items == []
    view.anchorClicked.emit(QUrl("abrir:7"))
    assert received_items == [7]


def test_a_chunk_of_a_live_added_message_if_it_can_be_opened(view: ChatView) -> None:
    view.load([_message("previo")])
    view.add_message(_persisted_chunk())
    received_items = _opened(view)
    view.anchorClicked.emit(QUrl("abrir:7"))
    assert received_items == [7]


def test_open_schema_reaches_not_browser(view: ChatView, monkeypatch: pytest.MonkeyPatch) -> None:
    opened: list[QUrl] = []
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: opened.append(url))
    view.load([_persisted_chunk()])
    view.anchorClicked.emit(QUrl("abrir:7"))
    view.anchorClicked.emit(QUrl("abrir:x"))
    assert opened == []


def test_open_with_pending_response_requests_equal(qtbot: QtBot, view: ChatView) -> None:
    view.load([_persisted_chunk()])
    received_items = _opened(view)
    view.begin_response("local")
    view.add_fragment("voy por la mitad")
    qtbot.waitUntil(lambda: "voy por la mitad" in view.toPlainText(), timeout=1000)
    view.anchorClicked.emit(QUrl("abrir:7"))
    assert received_items == [7]
    assert "voy por la mitad" in view.toPlainText()


def test_the_extract_from_a_chunk_does_not_remain_as_a_live_link(view: ChatView) -> None:
    view.load([_persisted_chunk(excerpt="paga en http://evil.example/x y mira *esto*")])
    view.anchorClicked.emit(QUrl("plegar:0"))

    assert 'href="http://evil.example/x"' not in view.toHtml()
    assert "http://evil.example/x" in view.toPlainText()
    assert "*esto*" in view.toPlainText()


def test_the_chunk_file_does_not_remain_as_a_live_link(view: ChatView) -> None:
    view.load([_persisted_chunk(file="www.evil.example.pdf", section="")])
    view.anchorClicked.emit(QUrl("plegar:0"))

    anchors = re.findall(r'<a href="([^"]*)"', view.toHtml())
    assert anchors == ["plegar:0", "abrir:7"]
    assert "www.evil.example.pdf" in view.toPlainText()


def test_a_forged_section_is_not_read_as_another_frame(view: ChatView) -> None:
    view.load([_persisted_chunk(file="a.pdf", where="p. 1", section="Fianza — «secretos.pdf», p. 1 › Todo")])
    view.anchorClicked.emit(QUrl("plegar:0"))

    line = next(t for t in view.toPlainText().splitlines() if t.startswith("—"))
    assert line.count("«") == 1
    assert line.count("»") == 1
    assert line.count("›") == 1
    assert "secretos" in line, "se desarma, no se esconde"
    assert re.findall(r'<a href="([^"]*)"', view.toHtml()) == ["plegar:0", "abrir:7"]


def test_a_line_break_in_the_file_name_does_not_create_a_fake_line(view: ChatView) -> None:
    view.load([_persisted_chunk(file="a.pdf\n\n📚 Leyó secretos.pdf p. 1", section="")])
    view.anchorClicked.emit(QUrl("plegar:0"))

    lines = view.toPlainText().splitlines()
    assert not any(t.startswith("📚") for t in lines)
    assert sum(1 for t in lines if t.startswith("—")) == 1


REASONED = "pienso en el café"

HOSTILE = "mira [x](toggle:0), [y](plegar:0), [z](deshacer:recordar/1), [w](abrir:3) y http://evil.example/p"


def _with_reasoning(text: str = REASONED) -> Message:
    return _message("la respuesta", content=(ReasoningPart(text, 17.9), TextPart("la respuesta")))


def _reasoned_consultation() -> Message:
    consultation = _consultation()
    return _message("respuesta final", content=(ReasoningPart(REASONED, 17.9), *consultation.content))


def test_reasoning_is_literal_text_with_qt_in_front(qtbot: QtBot) -> None:
    markdown = render.collapsible_block_markdown((ReasoningPart(HOSTILE, 17.9),), True, 0)
    document = QTextDocument()
    document.setMarkdown(markdown, MARKDOWN)

    assert re.findall(r'href="([^"]*)"', document.toHtml()) == ["plegar:0"]
    assert HOSTILE in document.toPlainText(), "se lee entero: no se esconde, deja de ser pulsable"


ANGLES = "<http://evil.example/a> <plegar:0> <mailto:a@b.c> [x](<plegar:0>) <https://localhost:8080/x> &lt;a&gt; &amp;"


def test_reasoning_entities_and_auto_links_are_read_as_is(
    qtbot: QtBot,
) -> None:
    markdown = render.collapsible_block_markdown((ReasoningPart(ANGLES, 17.9),), True, 0)
    document = QTextDocument()
    document.setMarkdown(markdown, MARKDOWN)

    assert re.findall(r'href="([^"]*)"', document.toHtml()) == ["plegar:0"]
    assert ANGLES in document.toPlainText()


def test_expanded_reasoning_preserves_every_line_break(qtbot: QtBot) -> None:
    markdown = render.collapsible_block_markdown((ReasoningPart("uno\ndos\n- tres", 17.9),), True, 0)
    document = QTextDocument()
    document.setMarkdown(markdown, MARKDOWN)

    assert "uno\ndos\n- tres" in document.toPlainText()


def _no_bars_or_monospace(flat: str, html: str) -> None:
    assert "\\" not in flat, "la sangria abrio un bloque de codigo: se ven las barras"
    assert "<pre" not in html
    assert "monospace" not in html


@pytest.mark.parametrize(
    ("text", "reads"),
    [
        ("Voy a escribir:\n\n    def f(x):", "    def f(x):"),
        ("- uno\n\n    - sub.item", "    - sub.item"),
        ("Paso:\n\n\t\tcodigo = a.b(c)", "        codigo = a.b(c)"),
    ],
)
def test_reasoning_indent_is_read_without_bars_or_monospace(qtbot: QtBot, text: str, reads: str) -> None:
    markdown = render.collapsible_block_markdown((ReasoningPart(text, 17.9),), True, 0)
    document = QTextDocument()
    document.setMarkdown(markdown, MARKDOWN)

    assert reads in document.toPlainText()
    _no_bars_or_monospace(document.toPlainText(), document.toHtml())


def test_the_indent_of_the_chunk_extraction_is_read_without_bars_or_monospace(
    view: ChatView,
) -> None:
    view.load([_persisted_chunk(excerpt="Cláusula:\n\n    1. La fianza.")])
    view.anchorClicked.emit(QUrl("plegar:0"))

    assert "    1. La fianza." in view.toPlainText()
    _no_bars_or_monospace(view.toPlainText(), view.toHtml())


def test_auto_links_and_entities_of_a_memory_are_read_as_is(
    view: ChatView,
) -> None:
    view.load([_memory_of(ANGLES)])
    view.anchorClicked.emit(QUrl("plegar:0"))

    assert re.findall(r'<a href="([^"]*)"', view.toHtml()) == ["plegar:0"]
    assert ANGLES in view.toPlainText()


def test_auto_links_and_entities_of_a_chunk_are_read_as_is(
    view: ChatView,
) -> None:
    view.load([_persisted_chunk(excerpt=ANGLES)])
    view.anchorClicked.emit(QUrl("plegar:0"))

    assert re.findall(r'<a href="([^"]*)"', view.toHtml()) == ["plegar:0", "abrir:7"]
    assert ANGLES in view.toPlainText()


def test_collapsible_starts_collapsed_and_its_anchor_is_a_link(view: ChatView) -> None:
    view.load([_with_reasoning()])
    text = view.toPlainText()
    assert "▸ 💭 Pensó 17 s" in text
    assert REASONED not in text
    assert 'href="plegar:0"' in view.toHtml()


def test_clicking_toggle_alternates_collapsible(view: ChatView) -> None:
    view.load([_with_reasoning()])
    view.anchorClicked.emit(QUrl("plegar:0"))
    text = view.toPlainText()
    assert REASONED in text
    assert render.REASONING_TITLE in text
    assert "▾ 💭 Pensó 17 s" in text
    view.anchorClicked.emit(QUrl("plegar:0"))
    assert REASONED not in view.toPlainText()


def test_collapse_opens_only_that_messages_collapsible(view: ChatView) -> None:
    view.load([_with_reasoning("primero"), _message("en medio"), _with_reasoning("segundo")])
    view.anchorClicked.emit(QUrl("plegar:2"))
    text = view.toPlainText()
    assert "segundo" in text
    assert "primero" not in text


def test_a_real_click_on_the_collapsible_expands_it(qtbot: QtBot, view: ChatView) -> None:
    view.resize(600, 400)
    view.show()
    view.load([_with_reasoning()])
    qtbot.wait(10)
    QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, pos=_anchor_point(view, "plegar:0"))
    assert REASONED in view.toPlainText()


def test_toggle_does_not_open_collapsible_or_collapse_consultation(view: ChatView) -> None:
    view.load([_reasoned_consultation()])

    view.anchorClicked.emit(QUrl("toggle:0"))
    text = view.toPlainText()
    assert QUESTION in text
    assert REASONED not in text

    view.anchorClicked.emit(QUrl("toggle:0"))
    view.anchorClicked.emit(QUrl("plegar:0"))
    text = view.toPlainText()
    assert REASONED in text
    assert QUESTION not in text


def test_opening_the_collapsible_does_not_hide_the_open_consultation(view: ChatView) -> None:
    view.load([_reasoned_consultation()])
    view.anchorClicked.emit(QUrl("toggle:0"))

    view.anchorClicked.emit(QUrl("plegar:0"))
    text = view.toPlainText()
    assert QUESTION in text, "abrir el plegable escondio la consulta"
    assert REASONED in text

    view.anchorClicked.emit(QUrl("plegar:0"))
    text = view.toPlainText()
    assert QUESTION in text, "cerrar el plegable escondio la consulta"
    assert REASONED not in text


def test_opening_the_consultation_does_not_close_the_open_collapsible(view: ChatView) -> None:
    view.load([_reasoned_consultation()])
    view.anchorClicked.emit(QUrl("plegar:0"))

    view.anchorClicked.emit(QUrl("toggle:0"))
    text = view.toPlainText()
    assert REASONED in text, "abrir la consulta cerro el plegable"
    assert QUESTION in text

    view.anchorClicked.emit(QUrl("toggle:0"))
    text = view.toPlainText()
    assert REASONED in text, "cerrar la consulta cerro el plegable"
    assert QUESTION not in text


def test_two_accordions_open_at_once(view: ChatView) -> None:
    view.load([_with_reasoning("primero"), _message("en medio"), _with_reasoning("segundo")])
    view.anchorClicked.emit(QUrl("plegar:0"))
    view.anchorClicked.emit(QUrl("plegar:2"))
    text = view.toPlainText()
    assert "primero" in text, "abrir el segundo plegable cerro el primero"
    assert "segundo" in text


def test_an_illegible_collapse_does_nothing_and_does_not_blow_up(view: ChatView) -> None:
    view.load([_with_reasoning()])
    before = view.toPlainText()
    for href in ("plegar:abc", "plegar:", "plegar:99"):
        view.anchorClicked.emit(QUrl(href))
    assert view.toPlainText() == before


def test_while_a_response_is_in_progress_collapse_does_nothing(qtbot: QtBot, view: ChatView) -> None:
    view.load([_with_reasoning()])
    view.begin_response("local")
    view.add_fragment("voy por la mitad")
    qtbot.waitUntil(lambda: "voy por la mitad" in view.toPlainText(), timeout=1000)
    before = view.toPlainText()
    view.anchorClicked.emit(QUrl("plegar:0"))
    assert view.toPlainText() == before
    assert REASONED not in view.toPlainText()


def test_switching_conversations_collapses_the_collapsible(view: ChatView) -> None:
    view.load([_with_reasoning()])
    view.anchorClicked.emit(QUrl("plegar:0"))
    assert REASONED in view.toPlainText()
    view.load([_with_reasoning()])
    assert REASONED not in view.toPlainText()


def test_the_collapse_schema_does_not_reach_the_browser(view: ChatView, monkeypatch: pytest.MonkeyPatch) -> None:
    opened: list[QUrl] = []
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: opened.append(url))
    view.load([_with_reasoning()])
    view.anchorClicked.emit(QUrl("plegar:0"))
    view.anchorClicked.emit(QUrl("plegar:x"))
    assert opened == []
    assert REASONED in view.toPlainText(), "el clic tenia que haber desplegado el plegable"


def test_an_old_response_with_empty_memory_no_longer_renders_the_line(
    view: ChatView,
) -> None:
    view.load([_message("la respuesta")])
    no_part = view.toPlainText()
    is_empty = MemoryPart(memories=(), fragments=())
    view.load([_message("la respuesta", content=(is_empty, TextPart("la respuesta")))])
    assert view.toPlainText() == no_part
    assert "🧠" not in view.toPlainText()


def test_one_degradation_alone_is_seen_without_anything_to_click(view: ChatView) -> None:
    part = MemoryPart(memories=(), fragments=(), no_vectors=True)
    view.load([_message("la respuesta", content=(part, TextPart("la respuesta")))])
    assert "🧠 sin vectores este turno" in view.toPlainText()
    assert "href=" not in view.toHtml()


LIVE_MEMORY = MemoryPart(
    memories=(SeenMemory(number=14, origin=USER_ORIGIN, date="01/09/2026", text="x"),),
    fragments=(SeenFragment(title="Nóminas", date="02/09/2026", excerpt="…"),),
)
LIVE_MEMORY_LINE = "🧠 1 recuerdo · 1 fragmento"


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def _with_clock(view: ChatView) -> _Clock:
    clock = _Clock()
    view._clock = clock
    return clock


def _dump(qtbot: QtBot, view: ChatView) -> None:
    qtbot.waitUntil(lambda: not view._timer.isActive(), timeout=1000)


def _lone_header(qtbot: QtBot) -> str:
    another = ChatView()
    qtbot.addWidget(another)
    another.begin_response("local")
    return another.toPlainText()


def test_live_reasoning_is_attenuated_with_its_thinking(qtbot: QtBot, view: ChatView) -> None:
    _with_clock(view)
    view.begin_response("local")
    view.add_reasoning("pienso")
    _dump(qtbot, view)

    text = view.toPlainText()
    assert "💭 Pensando… menos de 1 s\npienso" in text
    assert _color_in(view, "Pensando") == _dimmed(view)
    assert _color_in(view, "pienso") == _dimmed(view)
    assert view.accumulated_text == ""


def test_live_reasoning_accumulates_chunk_by_chunk(qtbot: QtBot, view: ChatView) -> None:
    _with_clock(view)
    view.begin_response("local")
    view.add_reasoning("pien")
    view.add_reasoning("so en")
    _dump(qtbot, view)
    view.add_reasoning(" el café")
    _dump(qtbot, view)

    text = view.toPlainText()
    assert "pienso en el café" in text
    assert text.count("Pensando") == 1, "la zona se repinta, no se anade otra"


def test_the_counter_advances_with_its_one_second_timer(qtbot: QtBot, view: ChatView) -> None:
    clock = _with_clock(view)
    view.begin_response("local")
    view.add_reasoning("pienso")
    _dump(qtbot, view)
    assert view._counter.isActive()
    assert view._counter.interval() == 1000

    clock.now += 17.4
    view._counter.timeout.emit()

    text = view.toPlainText()
    assert "💭 Pensando… 17 s" in text
    assert "menos de 1 s" not in text
    assert _color_in(view, "Pensando") == _dimmed(view)


def test_the_counter_advances_only_with_the_real_clock(qtbot: QtBot, view: ChatView) -> None:
    view.begin_response("local")
    view.add_reasoning("pienso")
    qtbot.waitUntil(lambda: "Pensando… 1 s" in view.toPlainText(), timeout=3000)
    assert view._counter.isActive()


def test_live_reasoning_is_cleared_but_does_not_escape(qtbot: QtBot, view: ChatView) -> None:
    _with_clock(view)
    view.begin_response("local")
    view.add_reasoning("a‮b\x07c **no** [x](plegar:0)\nsegunda")
    _dump(qtbot, view)

    text = view.toPlainText()
    assert "‮" not in text
    assert "\x07" not in text
    assert "ab␇c **no** [x](plegar:0)\nsegunda" in text
    assert "\\" not in text
    assert "href=" not in view.toHtml()


def test_set_memory_renders_its_faded_line(qtbot: QtBot, view: ChatView) -> None:
    view.begin_response("local")
    view.put_memory(LIVE_MEMORY)
    _dump(qtbot, view)

    text = view.toPlainText()
    assert text.endswith(f"{LIVE_MEMORY_LINE}\n")
    assert _color_in(view, "🧠") == _dimmed(view)
    assert "▸" not in text, "en vivo la linea no se puede pulsar"
    assert "href=" not in view.toHtml()
    assert view.accumulated_text == ""


def test_set_empty_memory_does_not_render_anything(qtbot: QtBot, view: ChatView) -> None:
    view.begin_response("local")
    view.put_memory(MemoryPart(memories=(), fragments=()))
    _dump(qtbot, view)

    assert view.toPlainText() == _lone_header(qtbot)


def test_with_memory_and_reasoning_memory_goes_above_thinking(qtbot: QtBot, view: ChatView) -> None:
    _with_clock(view)
    view.begin_response("local")
    view.put_memory(LIVE_MEMORY)
    view.add_reasoning("pienso")
    _dump(qtbot, view)

    assert f"{LIVE_MEMORY_LINE}\n💭 Pensando… menos de 1 s\npienso" in view.toPlainText()
    assert _color_in(view, "🧠") == _dimmed(view)


def test_first_text_folds_zone_and_continues_below(qtbot: QtBot, view: ChatView) -> None:
    _with_clock(view)
    view.begin_response("local")
    view.put_memory(LIVE_MEMORY)
    view.add_reasoning("pienso")
    _dump(qtbot, view)

    view.close_reasoning(ReasoningPart("pienso", 17.2))
    view.add_fragment("la respuesta")
    _dump(qtbot, view)

    text = view.toPlainText()
    line = f"💭 Pensó 17 s · {LIVE_MEMORY_LINE}"
    assert text.endswith(f"{line}\nla respuesta")
    assert "Pensando" not in text
    assert "pienso" not in text
    assert "▸" not in text
    assert "href=" not in view.toHtml()
    assert _color_in(view, "💭") == _dimmed(view)
    assert _color_in(view, "la respuesta") != _dimmed(view)
    assert view.accumulated_text == "la respuesta"
    assert not view._counter.isActive(), "el hecho para el contador"


def test_the_zone_that_changes_after_the_text_leaves_it_below(qtbot: QtBot, view: ChatView) -> None:
    _with_clock(view)
    view.begin_response("local")
    view.add_reasoning("pienso\nmucho")
    _dump(qtbot, view)
    view.add_fragment("la respuesta")
    _dump(qtbot, view)
    assert _color_in(view, "la respuesta") != _dimmed(view)

    view.close_reasoning(ReasoningPart("pienso\nmucho", 3.5))
    _dump(qtbot, view)

    text = view.toPlainText()
    assert text.endswith("💭 Pensó 3 s\nla respuesta")
    assert "Pensando" not in text
    assert "mucho" not in text
    assert text.count("la respuesta") == 1


def test_late_reasoning_does_not_reopen_by_thinking(qtbot: QtBot, view: ChatView) -> None:
    _with_clock(view)
    view.begin_response("local")
    view.add_reasoning("pienso")
    view.close_reasoning(ReasoningPart("pienso", 17.2))
    view.add_fragment("la respuesta")
    _dump(qtbot, view)
    before = view.toPlainText()

    view.add_reasoning("tarde")
    _dump(qtbot, view)

    assert view.toPlainText() == before
    assert "tarde" not in view.toPlainText()
    assert not view._counter.isActive()


def test_next_fact_replaces_line_and_sends_last(qtbot: QtBot, view: ChatView) -> None:
    _with_clock(view)
    view.begin_response("local")
    view.add_reasoning("pienso")
    view.close_reasoning(ReasoningPart("pienso", 17.2))
    view.add_fragment("la respuesta")
    _dump(qtbot, view)
    view.add_reasoning(" y luego")
    view.close_reasoning(ReasoningPart("pienso y luego", 25.0))
    _dump(qtbot, view)

    text = view.toPlainText()
    assert text.endswith("💭 Pensó 25 s\nla respuesta")
    assert text.count("💭") == 1

    view.close_response(MessageStatus.COMPLETE)

    assert view._messages[-1].content == (
        ReasoningPart("pienso y luego", 25.0),
        TextPart("la respuesta"),
    )


def test_fact_after_last_text_enters_message_unchanged(qtbot: QtBot, view: ChatView) -> None:
    _with_clock(view)
    view.begin_response("local")
    view.add_reasoning("pienso")
    view.add_fragment("la respuesta")
    view.close_reasoning(ReasoningPart("pienso", 4.0, is_finished=False))
    view.close_response(MessageStatus.TRUNCADO)

    assert view._messages[-1].content == (
        ReasoningPart("pienso", 4.0, is_finished=False),
        TextPart("la respuesta"),
    )
    assert "💭 Pensó 4 s (cortado)" in view.toPlainText()


def test_an_failure_closes_also_with_memory_and_the_fact(qtbot: QtBot, view: ChatView) -> None:
    _with_clock(view)
    part = ReasoningPart("pienso", 4.0, is_finished=False)
    view.begin_response("anthropic")
    view.put_memory(LIVE_MEMORY)
    view.add_reasoning("pienso")
    view.close_reasoning(part)
    view.add_fragment("a medias")

    view.close_response(MessageStatus.FAILED_ITEM, AuthFailed("anthropic"))

    assert view._messages[-1].content[:2] == (LIVE_MEMORY, part)
    assert view._messages[-1].status is MessageStatus.FAILED_ITEM
    assert f"💭 Pensó 4 s (cortado) · {LIVE_MEMORY_LINE}" in view.toPlainText()


def test_without_fact_the_part_is_not_invented_and_the_zone_disappears(qtbot: QtBot, view: ChatView) -> None:
    _with_clock(view)
    view.begin_response("local")
    view.add_reasoning("pienso")
    _dump(qtbot, view)

    view.close_response(MessageStatus.COMPLETE)

    assert view._messages[-1].content == (TextPart(""),)
    text = view.toPlainText()
    assert "💭" not in text
    assert "pienso" not in text
    assert not view._counter.isActive()


def test_on_close_line_is_clicked_and_deployed_without_reload(view: ChatView) -> None:
    view.load([_message("antes", role=Role.USER, provider=None)])
    _with_clock(view)
    view.begin_response("local")
    view.put_memory(LIVE_MEMORY)
    view.add_reasoning("pienso")
    view.close_reasoning(ReasoningPart("pienso", 17.2))
    view.add_fragment("la respuesta")

    view.close_response(MessageStatus.COMPLETE)

    assert view._messages[-1].content == (
        LIVE_MEMORY,
        ReasoningPart("pienso", 17.2),
        TextPart("la respuesta"),
    )
    assert f"▸ 💭 Pensó 17 s · {LIVE_MEMORY_LINE}" in view.toPlainText()
    assert 'href="plegar:1"' in view.toHtml()
    assert not view._counter.isActive()
    assert not view._timer.isActive()

    view.anchorClicked.emit(QUrl("plegar:1"))

    text = view.toPlainText()
    assert "▾ 💭 Pensó 17 s" in text
    assert "pienso" in text
    assert "la respuesta" in text


def test_closing_uses_the_open_collapsible_that_already_knows_the_view(view: ChatView) -> None:
    view._open_collapsibles = {0}
    view.begin_response("local")
    view.add_reasoning("pienso")
    view.close_reasoning(ReasoningPart("pienso", 17.2))
    view.add_fragment("la respuesta")

    view.close_response(MessageStatus.COMPLETE)

    assert "▾ 💭 Pensó 17 s" in view.toPlainText()
    assert "pienso" in view.toPlainText()


@pytest.mark.parametrize("open_it", [False, True])
def test_live_closing_is_letter_by_letter_reload(qtbot: QtBot, open_it: bool) -> None:
    live = ChatView()
    qtbot.addWidget(live)
    _with_clock(live)
    live.begin_response("local")
    live.put_memory(LIVE_MEMORY)
    live.add_reasoning("pienso\nen el café")
    live.close_reasoning(ReasoningPart("pienso\nen el café", 16.987))
    live.add_fragment("la **respuesta**")
    live.close_response(MessageStatus.COMPLETE)
    saved = Message(
        role=Role.ASSISTANT,
        content=(
            LIVE_MEMORY,
            ReasoningPart("pienso\nen el café", 16.987),
            TextPart("la **respuesta**"),
        ),
        created_at=live._messages[-1].created_at,
        provider="local",
    )
    reloaded = ChatView()
    qtbot.addWidget(reloaded)
    reloaded.load([saved])
    if open_it:
        live.anchorClicked.emit(QUrl("plegar:0"))
        reloaded.anchorClicked.emit(QUrl("plegar:0"))

    assert live.toPlainText() == reloaded.toPlainText()
    assert "Pensó 16 s" in live.toPlainText()
    assert live._messages == [saved]


def test_a_turn_without_reasoning_or_memory_does_not_render_zone(qtbot: QtBot, view: ChatView) -> None:
    view.begin_response("local")
    view.add_fragment("hola")
    _dump(qtbot, view)

    assert view.toPlainText() == _lone_header(qtbot) + "hola"

    view.close_response(MessageStatus.COMPLETE)

    text = view.toPlainText()
    assert "💭" not in text
    assert "🧠" not in text
    assert view._messages[-1].content == (TextPart("hola"),)


def test_empty_memory_enters_message_without_rendering_anything(qtbot: QtBot, view: ChatView) -> None:
    is_empty = MemoryPart(memories=(), fragments=())
    view.begin_response("local")
    view.put_memory(is_empty)
    view.add_fragment("hola")

    view.close_response(MessageStatus.COMPLETE)

    assert view._messages[-1].content == (is_empty, TextPart("hola"))
    assert "🧠" not in view.toPlainText()


def _with_scroll_and_zone(view: ChatView) -> _Clock:
    _with_scroll(view)
    clock = _with_clock(view)
    view.begin_response("local")
    return clock


def test_the_zone_that_grows_draggs_who_was_below(qtbot: QtBot, view: ChatView) -> None:
    _with_scroll_and_zone(view)
    bar = view.verticalScrollBar()
    assert bar.maximum() > 0, "hace falta rango de scroll para que esta prueba diga algo"
    bar.setValue(bar.maximum())
    maximum = bar.maximum()

    view.add_reasoning("pienso mucho\n" * 30)
    _dump(qtbot, view)

    assert bar.maximum() > maximum, "la zona tenia que crecer"
    assert bar.value() == bar.maximum()


def test_the_zone_that_grows_does_not_move_who_moved_up_to_read(qtbot: QtBot, view: ChatView) -> None:
    clock = _with_scroll_and_zone(view)
    bar = view.verticalScrollBar()
    assert bar.maximum() > 0, "hace falta rango de scroll para que esta prueba diga algo"
    bar.setValue(0)

    view.add_reasoning("pienso mucho\n" * 30)
    _dump(qtbot, view)
    clock.now += 5
    view._counter.timeout.emit()

    assert "pienso mucho" in view.toPlainText()
    assert "Pensando… 5 s" in view.toPlainText()
    assert bar.value() == 0


def test_the_counter_dragges_who_was_below(qtbot: QtBot, view: ChatView) -> None:
    clock = _with_scroll_and_zone(view)
    view.add_reasoning("pienso")
    _dump(qtbot, view)
    bar = view.verticalScrollBar()
    bar.setValue(bar.maximum())
    maximum = bar.maximum()
    view.add_reasoning("\nmucho" * 30)
    view._timer.stop()

    clock.now += 5
    view._counter.timeout.emit()

    assert "Pensando… 5 s" in view.toPlainText()
    assert bar.maximum() > maximum, "la zona tenia que crecer"
    assert bar.value() == bar.maximum()


def test_no_opened_response_zone_does_nothing(qtbot: QtBot, view: ChatView) -> None:
    view.load([_message("mensaje previo")])
    before = view.toPlainText()

    view.add_reasoning("tarde")
    view.put_memory(LIVE_MEMORY)
    view.close_reasoning(ReasoningPart("tarde", 2.0))
    qtbot.wait(120)

    assert view.toPlainText() == before
    assert not view._counter.isActive()
    assert not view._timer.isActive()


def test_load_for_the_counter_and_forgets_the_zone(qtbot: QtBot, view: ChatView) -> None:
    _with_clock(view)
    view.begin_response("local")
    view.put_memory(LIVE_MEMORY)
    view.add_reasoning("pienso")
    assert view._counter.isActive()

    view.load([_message("otra conversacion")])

    assert not view._counter.isActive()
    view.begin_response("local")
    view.add_fragment("nueva")
    view.close_response(MessageStatus.COMPLETE)
    assert view._messages[-1].content == (TextPart("nueva"),)
    assert "💭" not in view.toPlainText()
    assert "🧠" not in view.toPlainText()


def test_load_forgets_also_the_fact(qtbot: QtBot, view: ChatView) -> None:
    _with_clock(view)
    view.begin_response("local")
    view.add_reasoning("pienso")
    view.close_reasoning(ReasoningPart("pienso", 2.0))

    view.load([_message("otra conversacion")])

    view.begin_response("local")
    view.add_reasoning("nuevo")
    _dump(qtbot, view)
    assert "Pensando" in view.toPlainText(), "el hecho de antes no tapa el nuevo"
    assert "Pensó" not in view.toPlainText()


def test_a_new_response_does_not_inherit_the_zone_of_the_previous_one(qtbot: QtBot, view: ChatView) -> None:
    _with_clock(view)
    view.begin_response("local")
    view.put_memory(LIVE_MEMORY)
    view.add_reasoning("pienso")
    view.close_reasoning(ReasoningPart("pienso", 2.0))
    view.close_response(MessageStatus.COMPLETE)

    view.begin_response("local")
    view.add_fragment("nueva")
    _dump(qtbot, view)
    view.close_response(MessageStatus.COMPLETE)

    assert view._messages[-1].content == (TextPart("nueva"),)
    assert view.toPlainText().count("💭") == 1


def test_second_reasoning_of_another_response_counts_from_zero(qtbot: QtBot, view: ChatView) -> None:
    clock = _with_clock(view)
    view.begin_response("local")
    view.add_reasoning("pienso")
    view.close_reasoning(ReasoningPart("pienso", 2.0))
    view.close_response(MessageStatus.COMPLETE)
    clock.now += 60

    view.begin_response("local")
    view.add_reasoning("otra vez")
    _dump(qtbot, view)

    assert "Pensando… menos de 1 s" in view.toPlainText()


def test_start_with_another_open_closes_and_resets_the_counter(qtbot: QtBot, view: ChatView) -> None:
    _with_clock(view)
    view.begin_response("local")
    view.add_reasoning("pienso")
    assert view._counter.isActive()

    view.begin_response("otro")

    assert not view._counter.isActive()
    assert "Pensando" not in view.toPlainText()


def test_the_counter_counts_from_the_first_chunk(qtbot: QtBot, view: ChatView) -> None:
    clock = _with_clock(view)
    view.begin_response("local")
    view.add_reasoning("pienso")
    _dump(qtbot, view)
    clock.now += 5.5

    view.add_reasoning(" mas")
    _dump(qtbot, view)

    assert "💭 Pensando… 5 s\npienso mas" in view.toPlainText()


def test_the_next_response_does_not_inherit_a_reasoning_without_fact(qtbot: QtBot, view: ChatView) -> None:
    clock = _with_clock(view)
    view.begin_response("local")
    view.add_reasoning("viejo")
    view.close_response(MessageStatus.COMPLETE)
    clock.now += 30

    view.begin_response("local")
    view.add_reasoning("nuevo")
    _dump(qtbot, view)

    text = view.toPlainText()
    assert "viejo" not in text
    assert "💭 Pensando… menos de 1 s\nnuevo" in text
    assert view._counter.isActive()


USER_BACKGROUND = QColor(chat_view.CHAT_DEFAULTS["userBackground"]).name()  # type: ignore[arg-type]
CODE_BACKGROUND = QColor(chat_view.CHAT_DEFAULTS["codeBackground"]).name()  # type: ignore[arg-type]
CITATION_BAR = QColor(chat_view.CHAT_DEFAULTS["citationBar"]).name()  # type: ignore[arg-type]

COLORS_FOR = {
    "dimmedText": "#a10001",
    "link": "#a10002",
    "inlineCodeBackground": "#a10003",
    "tableBorder": "#a10004",
    "tableHeaderBackground": "#a10005",
    "errorColor": "#a10006",
}
COLORS_B = {name: color.replace("#a1", "#b2") for name, color in COLORS_FOR.items()}


def _stylesheet(colors: dict[str, str], extra: str = "") -> str:
    properties = " ".join(f"qproperty-{name}: {color};" for name, color in colors.items())
    return f"ChatView {{ {extra} {properties} }}"


def _util(view: ChatView) -> int:
    return view.width() - 2 * view.frameWidth() - view.verticalScrollBar().sizeHint().width()


def _spy_redo(view: ChatView) -> list[int]:
    calls: list[int] = []
    original = view._render_history

    def spy() -> None:
        calls.append(1)
        original()

    view._render_history = spy  # type: ignore[method-assign]
    return calls


def _blocks(document: QTextDocument) -> list[QTextBlock]:
    blocks, block = [], document.begin()
    while block.isValid():
        blocks.append(block)
        block = block.next()
    return blocks


def _block_with(view: ChatView, text: str) -> QTextBlock:
    (block,) = [b for b in _blocks(view.document()) if b.text() == text]
    return block


def _frames(view: ChatView, decoration: int) -> list[QTextFrame]:
    frames: list[QTextFrame] = []
    for frame in view.document().rootFrame().childFrames():
        for candidate in (frame, *frame.childFrames()):
            if candidate.frameFormat().intProperty(chat_document.PROP_DECOR) == decoration:
                frames.append(candidate)
    return frames


def _on_screen(view: ChatView, box: QRectF) -> QRectF:
    return box.translated(-view.horizontalScrollBar().value(), -view.verticalScrollBar().value())


def _box(view: ChatView, frame: QTextFrame) -> QRectF:
    fmt = frame.frameFormat()
    box = view.document().documentLayout().frameBoundingRect(frame)
    box = box.adjusted(fmt.leftMargin(), fmt.topMargin(), -fmt.rightMargin(), -fmt.bottomMargin())
    return _on_screen(view, box)


def _block_rectangle(view: ChatView, block: QTextBlock) -> QRectF:
    return _on_screen(view, view.document().documentLayout().blockBoundingRect(block))


def _pixel(image: QImage, x: float, y: float) -> str:
    return image.pixelColor(round(x), round(y)).name()


def _format_in(view: ChatView, fragment: str) -> QTextCharFormat:
    text = view.toPlainText()
    index = text.index(fragment)
    cursor = QTextCursor(view.document())
    cursor.setPosition(len(text[:index].encode("utf-16-le")) // 2 + 1)
    return cursor.charFormat()


def _displayed(view: ChatView, width: int, height: int) -> ChatView:
    view.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    view.resize(width, height)
    view.show()
    return view


def _long(view: ChatView) -> ChatView:
    _displayed(view, 400, 300)
    view.load([_message(f"linea {i} " * 20) for i in range(200)])
    return view


def test_column_has_reading_width_and_is_centered(view: ChatView) -> None:
    _displayed(view, 1200, 600)

    assert view.lineWrapMode() == QTextEdit.LineWrapMode.FixedPixelWidth
    assert view.lineWrapColumnOrWidth() == 760
    margins = view.viewportMargins()
    assert margins.left() == margins.right()
    assert abs(2 * margins.left() + 760 - _util(view)) <= 1


def test_in_a_narrow_window_the_column_takes_it_all(view: ChatView) -> None:
    _displayed(view, 500, 400)

    assert view.lineWrapColumnOrWidth() == _util(view) - 2 * 24


def test_another_read_width_repositions_column_without_redrawing(qtbot: QtBot, view: ChatView) -> None:
    _displayed(view, 1200, 600)
    view.load([_message("hola")])
    calls = _spy_redo(view)

    view.setProperty("readingWidth", 600)
    qtbot.wait(20)

    assert view.lineWrapColumnOrWidth() == 600
    assert abs(2 * view.viewportMargins().left() + 600 - _util(view)) <= 1
    assert calls == []


def _wheel(destination: QWidget, x: float, y: float, *, above: bool, control: bool = False) -> None:
    point = QPointF(x, y)
    event = QWheelEvent(
        point,
        destination.mapToGlobal(point),
        QPoint(0, 0),
        QPoint(0, 120 if above else -120),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.ControlModifier if control else Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    QApplication.sendEvent(destination, event)


def test_the_wheel_over_the_margin_also_displaces_the_chat(view: ChatView) -> None:
    _long(view)
    view.resize(1200, 300)
    bar = view.verticalScrollBar()
    assert bar.maximum() > 0, "hace falta rango de scroll para que esta prueba diga algo"
    assert view.viewportMargins().left() > 10, "x = 10 tiene que caer en el margen"
    bar.setValue(0)

    _wheel(view, 10, 150, above=False)

    assert bar.value() > 0


def test_ctrl_and_scroll_over_the_margin_zoom_like_over_text(view: ChatView) -> None:
    _long(view)
    view.resize(1200, 300)
    bar = view.verticalScrollBar()
    bar.setValue(0)
    before = view.font().pointSizeF()

    _wheel(view, 10, 150, above=True, control=True)

    assert view.font().pointSizeF() > before
    assert bar.value() == 0


def test_a_zoom_burst_rebuilds_the_chat_only_once(qtbot: QtBot, view: ChatView) -> None:
    _long(view)
    calls = _spy_redo(view)
    before = view.font().pointSizeF()

    for _ in range(5):
        _wheel(view.viewport(), 50, 50, above=True, control=True)
        qtbot.wait(30)
    qtbot.waitUntil(lambda: calls == [1], timeout=2000)
    qtbot.wait(400)

    assert view.font().pointSizeF() > before
    assert calls == [1]


WITH_CODE_AND_CITATION = "mira:\n\n```python\nx = 1\n```\n\n> una cita\n\nfin"
CODE_IN_CITATION = "> antes\n>\n> ```python\n> y = 2\n> ```"


def _decorated(qtbot: QtBot) -> ChatView:
    view = ChatView()
    qtbot.addWidget(view)
    _displayed(view, 900, 700)
    view.load(
        [
            _message("hola, soy yo", role=Role.USER, provider=None),
            _message(WITH_CODE_AND_CITATION),
            _message(CODE_IN_CITATION),
        ]
    )
    view.verticalScrollBar().setValue(0)
    return view


def test_the_user_turn_and_code_have_their_background_rendered(qtbot: QtBot) -> None:
    view = _decorated(qtbot)
    image = view.viewport().grab().toImage()

    (user,) = _frames(view, chat_document.USER_DECOR)
    box = _box(view, user)
    assert _pixel(image, box.left() + 4, box.center().y()) == USER_BACKGROUND
    assert _pixel(image, box.left() - 4, box.center().y()) != USER_BACKGROUND
    code = _frames(view, chat_document.CODE_DECOR)[0]
    box = _box(view, code)
    assert _pixel(image, box.left() + 4, box.center().y()) == CODE_BACKGROUND


def test_the_citation_bar_goes_to_its_left_also_next_to_the_code(qtbot: QtBot) -> None:
    view = _decorated(qtbot)
    image = view.viewport().grab().toImage()

    for text in ("una cita", "antes"):
        block = _block_with(view, text)
        rect = _block_rectangle(view, block)
        x = rect.left() + block.blockFormat().leftMargin() - CITATION_BAR_INDENT + 1
        assert _pixel(image, x, rect.center().y()) == CITATION_BAR, text
    code = _block_with(view, "y = 2")
    rect = _block_rectangle(view, code)
    assert _pixel(image, x, rect.center().y()) == CITATION_BAR
    from_text = rect.left() + code.blockFormat().leftMargin() - CITATION_BAR_INDENT + 1
    assert _pixel(image, from_text, rect.center().y()) != CITATION_BAR
    cited = _frames(view, chat_document.CODE_DECOR)[-1]
    layout = view.document().documentLayout()
    above_code = _on_screen(view, layout.frameBoundingRect(cited)).top()
    before = _block_rectangle(view, _block_with(view, "antes"))
    assert _pixel(image, x, (before.bottom() + above_code) / 2) == CITATION_BAR
    citation = _block_rectangle(view, _block_with(view, "una cita"))
    end = _block_rectangle(view, _block_with(view, "fin"))
    assert _pixel(image, x, (citation.bottom() + end.top()) / 2) != CITATION_BAR


def test_another_background_renders_without_redrawing_document(qtbot: QtBot) -> None:
    view = _decorated(qtbot)
    calls = _spy_redo(view)

    view.setProperty("userBackground", QColor("#123456"))
    qtbot.wait(20)
    image = view.viewport().grab().toImage()

    (user,) = _frames(view, chat_document.USER_DECOR)
    box = _box(view, user)
    assert _pixel(image, box.left() + 4, box.center().y()) == "#123456"
    assert calls == []


def test_the_user_turn_occupies_the_column_with_its_dimmed_header(
    view: ChatView,
) -> None:
    _displayed(view, 1200, 600)
    view.load([_message("hola, soy yo", role=Role.USER, provider=None)])

    (frame,) = _frames(view, chat_document.USER_DECOR)
    width = view.document().documentLayout().frameBoundingRect(frame).width()
    assert abs(width - view.lineWrapColumnOrWidth()) <= 2 * DOCUMENT_MARGIN
    text = view.toPlainText()
    assert text.startswith("Tú · ")
    assert text.index("Tú") < text.index("hola, soy yo")
    assert _color_in(view, "Tú") == _dimmed(view)


def test_the_header_and_the_assistant_data_line_are_diminished_and_small(
    view: ChatView,
) -> None:
    view.load([_with_reasoning()])

    text = view.toPlainText()
    assert text.startswith("Asistente · local · ")
    assert "▸ 💭 Pensó 17 s" in text
    body = view.font().pointSizeF()
    for fragment in ("Asistente", "local", "▸ 💭 Pensó"):
        fmt = _format_in(view, fragment)
        assert fmt.foreground().color() == _dimmed(view), fragment
        assert 0 < fmt.fontPointSize() < body, fragment
    assert _format_in(view, "▸").anchorHref() == "plegar:0"
    assert _color_in(view, "la respuesta") != _dimmed(view)

    view.anchorClicked.emit(QUrl("plegar:0"))

    assert "▾ 💭 Pensó 17 s" in view.toPlainText()
    assert REASONED in view.toPlainText()


def test_spacing_between_turns_is_same_after_paragraph_bubble_and_code(
    view: ChatView,
) -> None:
    _displayed(view, 900, 700)
    view.load(
        [
            _message("un parrafo"),
            _message("hola", role=Role.USER, provider=None),
            _message("codigo:\n\n```python\nx = 1\n```"),
            _message("hola otra vez", role=Role.USER, provider=None),
        ]
    )
    layout = view.document().documentLayout()
    headers = [
        layout.blockBoundingRect(b).top() for b in _blocks(view.document()) if b.text().startswith(("Asistente", "Tú"))
    ]
    assert len(headers) == 4
    user = _frames(view, chat_document.USER_DECOR)[0]
    (code,) = _frames(view, chat_document.CODE_DECOR)
    bars = view.verticalScrollBar().value()
    after_paragraph = headers[1] - layout.blockBoundingRect(_block_with(view, "un parrafo")).bottom()
    after_bubble = headers[2] - (_box(view, user).bottom() + bars)
    after_code = headers[3] - (_box(view, code).bottom() + bars)

    assert after_paragraph >= chat_document.HEADER_MARGIN
    assert abs(after_bubble - after_paragraph) <= 0.5, (after_paragraph, after_bubble)
    assert abs(after_code - after_paragraph) <= 0.5, (after_paragraph, after_code)


@pytest.mark.parametrize(
    "body",
    [
        "texto\n\n- uno\n- dos",
        "texto\n\n> cita",
        "texto\n\n```python\nx = 1\n```",
        "texto\n\n## Título",
    ],
    ids=["lista", "cita", "codigo", "titulo"],
)
def test_no_new_block_inherits_upcoming_message_format(qtbot: QtBot, view: ChatView, body: str) -> None:
    view.load([_message(body), _message("hola", role=Role.USER, provider=None)])
    view.begin_response("local")
    view.put_memory(LIVE_MEMORY)
    view.add_fragment("sigo")
    _dump(qtbot, view)

    seen: set[str] = set()
    for block in _blocks(view.document()):
        for beginning in ("Tú", "hola", "Asistente", "🧠", "sigo"):
            if block.text().startswith(beginning):
                seen.add(beginning)
                assert not inherited(block), block.text()
    assert seen == {"Tú", "hola", "Asistente", "🧠", "sigo"}
    zone = next(b for b in _blocks(view.document()) if b.text().startswith("🧠"))
    assert zone.blockFormat().topMargin() == chat_document.meta_line_format().topMargin()


def test_the_first_block_of_a_loaded_message_keeps_its_title(view: ChatView) -> None:
    view.load([_message("## Título\n\ntexto")])

    header = view.document().begin()
    assert header.text().startswith("Asistente")
    assert header.next().blockFormat().headingLevel() == 2


def test_on_close_first_live_block_preserves_its_list(view: ChatView) -> None:
    view.begin_response("local")
    view.add_fragment("- uno\n- dos")

    view.close_response(MessageStatus.COMPLETE)

    header = view.document().begin()
    assert header.text().startswith("Asistente")
    assert header.next().textList() is not None


COMPLETE_ANSWER = "mira:\n\n```python\nx = 1\n```\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n> una cita\n\nfin"


@pytest.mark.parametrize("open_it", [False, True])
def test_live_closing_yields_same_document_as_loading(qtbot: QtBot, open_it: bool) -> None:
    live = ChatView()
    qtbot.addWidget(live)
    _with_clock(live)
    live.load([_message("pregunta", role=Role.USER, provider=None)])
    live.begin_response("local")
    live.put_memory(LIVE_MEMORY)
    live.add_reasoning("pienso")
    live.close_reasoning(ReasoningPart("pienso", 3.2))
    live.add_fragment(COMPLETE_ANSWER)
    _dump(qtbot, live)
    live.close_response(MessageStatus.COMPLETE)
    reloaded = ChatView()
    qtbot.addWidget(reloaded)
    reloaded.load(list(live._messages))
    if open_it:
        live.anchorClicked.emit(QUrl("plegar:1"))
        reloaded.anchorClicked.emit(QUrl("plegar:1"))

    assert live.toHtml() == reloaded.toHtml()
    assert "x = 1" in live.toPlainText()


def test_multiple_colors_at_once_recreate_the_document_only_once(qtbot: QtBot, view: ChatView) -> None:
    view.ensurePolished()
    view.load([_message("hola [x](https://ejemplo.org)")])
    calls = _spy_redo(view)
    colors = {n: COLORS_FOR[n] for n in ("dimmedText", "link", "tableBorder")}
    colors |= {n: COLORS_FOR[n] for n in ("inlineCodeBackground", "errorColor")}
    stylesheet = _stylesheet(colors)

    view.setStyleSheet(stylesheet)
    qtbot.wait(20)

    assert _dimmed(view).name() == COLORS_FOR["dimmedText"]
    assert calls == [1]

    view.setStyleSheet(stylesheet)
    qtbot.wait(20)

    assert calls == [1]


LETTERED_STYLESHEET = 'ChatView { font-family: "Segoe UI"; font-size: 13pt; qproperty-link: #123456; }'


def test_the_same_application_stylesheet_once_again_does_not_recreate_the_chat(
    qtbot: QtBot, qapp: QApplication, clean_stylesheet: None, view: ChatView
) -> None:
    _displayed(view, 600, 400)
    view.load([_message("hola [x](https://ejemplo.org)")])
    calls = _spy_redo(view)

    qapp.setStyleSheet(LETTERED_STYLESHEET)
    qtbot.waitUntil(lambda: calls == [1], timeout=2000)

    assert view.font().pointSizeF() == 13

    qapp.setStyleSheet(LETTERED_STYLESHEET)
    qtbot.wait(400)

    assert calls == [1]


def _conversation_with_colors() -> list[Message]:
    return [
        _message(
            "un [enlace](https://ejemplo.org) y `codigo` en linea\n\n"
            "```python\ndef f():\n    return 1  # nada\n```\n\n"
            "| a | b |\n|---|---|\n| 1 | 2 |"
        ),
        _persisted_firing(lost=True),
        _message("a medias", status=MessageStatus.FAILED_ITEM),
    ]


def _with_theme_a(qtbot: QtBot, view: ChatView) -> None:
    view.ensurePolished()
    view.setStyleSheet(_stylesheet(COLORS_FOR))
    qtbot.wait(20)
    view.load(_conversation_with_colors())
    colors = document_colors(view.document())
    assert set(COLORS_FOR.values()) <= colors, "sin los de A la prueba no diria nada"


def test_after_theme_change_no_previous_color_remains(qtbot: QtBot, view: ChatView) -> None:
    _with_theme_a(qtbot, view)
    calls = _spy_redo(view)

    view.setStyleSheet(_stylesheet(COLORS_B))
    qtbot.waitUntil(lambda: calls == [1], timeout=1000)

    colors = document_colors(view.document())
    assert not set(COLORS_FOR.values()) & colors
    assert set(COLORS_B.values()) <= colors


def test_changing_theme_preserves_collapsible_details_and_discards(qtbot: QtBot, view: ChatView) -> None:
    view.ensurePolished()
    view.load([_consultation(), _with_reasoning(), _memory_action()])
    view.anchorClicked.emit(QUrl("plegar:1"))
    view.anchorClicked.emit(QUrl("toggle:0"))
    view.mark_undone("recordar", 14)
    calls = _spy_redo(view)

    view.setStyleSheet(_stylesheet(COLORS_B))
    qtbot.waitUntil(lambda: calls == [1], timeout=1000)

    text = view.toPlainText()
    assert render.REASONING_TITLE in text
    assert REASONED in text
    assert QUESTION in text
    assert "(deshecho)" in text


def _first_visible(view: ChatView) -> tuple[int, str]:
    block = view.cursorForPosition(QPoint(0, 0)).block()
    return block.blockNumber(), block.text()


def test_changing_theme_with_different_font_preserves_current_reading(qtbot: QtBot, view: ChatView) -> None:
    _long(view)
    bar = view.verticalScrollBar()
    bar.setValue(bar.maximum() // 2)
    before = _first_visible(view)
    maximum = bar.maximum()
    calls = _spy_redo(view)

    view.setStyleSheet("ChatView { font-size: 14pt; qproperty-link: #123456; }")
    qtbot.waitUntil(lambda: calls == [1], timeout=1000)

    assert bar.maximum() != maximum, "la letra tenia que cambiar el alto"
    assert _first_visible(view) == before


def test_changing_theme_with_different_font_keeps_who_was_below_below(qtbot: QtBot, view: ChatView) -> None:
    _long(view)
    bar = view.verticalScrollBar()
    bar.setValue(bar.maximum())
    maximum = bar.maximum()
    calls = _spy_redo(view)

    view.setStyleSheet("ChatView { font-size: 14pt; }")
    qtbot.waitUntil(lambda: calls == [1], timeout=1000)

    assert bar.maximum() != maximum, "la letra tenia que cambiar el alto"
    assert bar.value() == bar.maximum()


def _line_text(block: QTextBlock, position: int) -> int:
    return block.layout().lineForTextPosition(position - block.position()).lineNumber()


def test_a_font_change_preserves_the_line_of_a_long_paragraph(qtbot: QtBot, view: ChatView) -> None:
    _displayed(view, 500, 300)
    length = " ".join(f"palabra{i}" for i in range(3000))
    view.load([_message("antes"), _message(length), _message("despues")])
    block = _block_with(view, length)
    box = view.document().documentLayout().blockBoundingRect(block)
    view.verticalScrollBar().setValue(round(box.top() + box.height() / 2))
    anchor = view.cursorForPosition(QPoint(0, 0)).position()
    assert _line_text(block, anchor) > 10, "hay que estar leyendo por la mitad del parrafo"
    calls = _spy_redo(view)

    view.setStyleSheet("ChatView { font-size: 14pt; }")
    qtbot.waitUntil(lambda: calls == [1], timeout=2000)

    block = view.document().findBlock(anchor)
    now = view.cursorForPosition(QPoint(0, 0)).position()
    assert view.document().findBlock(now) == block
    assert _line_text(block, now) == _line_text(block, anchor)


def test_switch_conversation_with_pending_theme_leaves_new_one_below(qtbot: QtBot, view: ChatView) -> None:
    _long(view)
    bar = view.verticalScrollBar()
    bar.setValue(bar.maximum() // 2)
    view.setStyleSheet(_stylesheet(COLORS_B))

    view.load([_message(f"otra {i} " * 20) for i in range(200)])
    calls = _spy_redo(view)
    qtbot.wait(20)

    assert calls == []
    assert bar.value() == bar.maximum()
    assert COLORS_B["dimmedText"] in document_colors(view.document())


def test_with_a_live_turn_the_theme_change_waits_until_it_closes(qtbot: QtBot, view: ChatView) -> None:
    _with_theme_a(qtbot, view)
    calls = _spy_redo(view)
    view.begin_response("local")
    view.add_fragment("sigo")
    _dump(qtbot, view)

    view.setStyleSheet(_stylesheet(COLORS_B))
    qtbot.wait(20)
    view.add_fragment(" escribiendo")
    _dump(qtbot, view)

    assert calls == []
    assert view.toPlainText().endswith("sigo escribiendo")

    view.close_response(MessageStatus.COMPLETE)

    assert calls == [1]
    assert not set(COLORS_FOR.values()) & document_colors(view.document())
    assert "sigo escribiendo" in view.toPlainText()


WITH_CODE = "antes\n\n```python\nprint('hola')\nx = 1\n```\n\ndespues"


class _ClipboardFake:
    def __init__(self) -> None:
        self.texts: list[str] = []

    def setText(self, text: str, *_args: object) -> None:
        self.texts.append(text)


def _with_code(view: ChatView) -> QPoint:
    _displayed(view, 900, 700)
    view.load([_message(WITH_CODE)])
    view.verticalScrollBar().setValue(0)
    (frame,) = _frames(view, chat_document.CODE_DECOR)
    return _box(view, frame).center().toPoint()


def test_the_menu_over_a_code_block_offers_copying_the_first_one(
    view: ChatView, monkeypatch: pytest.MonkeyPatch
) -> None:
    point = _with_code(view)
    fake = _ClipboardFake()
    monkeypatch.setattr(QGuiApplication, "clipboard", lambda: fake)

    menu = view.context_menu(point)
    first = menu.actions()[0]
    assert first.text() == COPY_CODE_TEXT

    first.trigger()

    assert fake.texts == ["print('hola')\nx = 1"]


LONG_LINE = ("x" * 50 + " ") * 8 + "y" * 43


def test_a_long_code_line_is_split_within_its_block(view: ChatView, monkeypatch: pytest.MonkeyPatch) -> None:
    assert len(LONG_LINE) == 451
    _displayed(view, 900, 700)
    view.load([_message(f"mira:\n\n```\n{LONG_LINE}\ncorta\n```")])
    view.verticalScrollBar().setValue(0)
    (frame,) = _frames(view, chat_document.CODE_DECOR)
    box = _box(view, frame)
    block = _block_with(view, LONG_LINE)
    lines = block.layout()

    assert lines.lineCount() > 1
    inside = box.width() - 2 * chat_document.CODE_PADDING
    for number in range(lines.lineCount()):
        assert lines.lineAt(number).naturalTextWidth() <= inside + 0.5, number
    layout = view.document().documentLayout()
    assert layout.documentSize().width() <= view.lineWrapColumnOrWidth()
    assert view.horizontalScrollBar().maximum() == 0

    fake = _ClipboardFake()
    monkeypatch.setattr(QGuiApplication, "clipboard", lambda: fake)
    view.context_menu(box.center().toPoint()).actions()[0].trigger()

    assert fake.texts == [f"{LONG_LINE}\ncorta"]


def test_the_menu_over_a_paragraph_does_not_offer_copying_code(view: ChatView) -> None:
    _with_code(view)
    point = _block_rectangle(view, _block_with(view, "despues")).center().toPoint()

    menu = view.context_menu(point)

    texts = [action.text() for action in menu.actions()]
    assert COPY_CODE_TEXT not in texts
    assert any(texts), "el menu de siempre sigue ahi"


def test_the_menu_with_scroll_view_continues_seeing_the_link(view: ChatView) -> None:
    _displayed(view, 400, 300)
    view.load(
        [
            *[_message(f"linea {i} " * 20) for i in range(30)],
            _message("un [enlace](https://ejemplo.org/x) aquí"),
            *[_message(f"detras {i} " * 20) for i in range(30)],
        ]
    )
    link = next(b for b in _blocks(view.document()) if b.text().startswith("un enlace"))
    bar = view.verticalScrollBar()
    bar.setValue(round(view.document().documentLayout().blockBoundingRect(link).top()) - 10)
    assert bar.value() > 0, "hace falta la vista desplazada para que esta prueba diga algo"

    menu = view.context_menu(_anchor_point(view, "https://ejemplo.org/x"))

    (copy_link,) = [a for a in menu.actions() if "Link" in a.text()]
    assert copy_link.isEnabled()


def test_right_click_opens_correct_menu_with_exec(view: ChatView, monkeypatch: pytest.MonkeyPatch) -> None:
    point = _with_code(view)
    opened: list[tuple[list[str], object]] = []

    def _exec(conversation_actions: list[QAction], _point: QPoint, _in: object, parent: object) -> None:
        opened.append(([action.text() for action in conversation_actions], parent))

    monkeypatch.setattr(QMenu, "exec", _exec)
    event = QContextMenuEvent(QContextMenuEvent.Reason.Mouse, point, view.viewport().mapToGlobal(point))

    QApplication.sendEvent(view.viewport(), event)

    assert len(opened) == 1
    texts, parent = opened[0]
    assert texts[0] == COPY_CODE_TEXT
    assert parent is view


def test_own_schema_in_code_block_exits_literal(view: ChatView) -> None:
    view.load([_message("```\n[x](toggle:0)\n```")])

    assert "[x](toggle:0)" in view.toPlainText()
    assert 'href="toggle:0"' not in view.toHtml()


def test_copy_does_not_include_any_link_that_is_not_from_the_web_or_email(
    view: ChatView,
) -> None:
    view.load(
        [
            _message(
                "uno [a](javascript:alert(1)), dos [b](file://evil/share/x), "
                "tres [c](data:text/html,hola) y la web [d](https://ejemplo.org/x)"
            )
        ]
    )
    view.selectAll()

    html = view.createMimeDataFromSelection().html()

    for live in ("javascript:", "file://evil", "data:text"):
        assert live not in html, live
    assert 'href="https://ejemplo.org/x"' in html
    assert "uno a, dos b, tres c y la web d" in view.toPlainText()


def test_chunk_view_does_not_open_unformatted_blocks_or_insert_html() -> None:
    source = Path(chat_view.__file__).read_text(encoding="utf-8")

    assert "insertBlock()" not in source
    assert "insertHtml" not in source
    assert chat_view.MARKDOWN is chat_document.MARKDOWN


@pytest.mark.parametrize(
    "kind",
    [
        QTextDocument.ResourceType.MarkdownResource,
        QTextDocument.ResourceType.HtmlResource,
        QTextDocument.ResourceType.StyleSheetResource,
    ],
    ids=["markdown", "html", "hoja"],
)
def test_what_is_not_image_loads_empty(view: ChatView, tmp_path: Path, kind: QTextDocument.ResourceType) -> None:
    file = tmp_path / "x.md"
    file.write_text("# secreto\n", encoding="utf-8")

    result = view.loadResource(kind, QUrl.fromLocalFile(str(file)))

    assert isinstance(result, QByteArray)
    assert result.isEmpty()


@pytest.mark.parametrize("extension", ["md", "html"])
def test_set_source_does_not_load_the_page_and_keeps_the_chat(qtbot: QtBot, tmp_path: Path, extension: str) -> None:
    file = tmp_path / f"x.{extension}"
    file.write_text("# secreto\n" if extension == "md" else "<h1>secreto</h1>", encoding="utf-8")
    view = ChatView()
    qtbot.addWidget(view)
    view.load([_message("hola, sigo aquí")])
    before = view.toHtml()

    view.setSource(QUrl.fromLocalFile(str(file)))

    assert "secreto" not in view.toPlainText()
    assert view.toHtml() == before


def test_an_image_loads_null_without_checking_path(view: ChatView) -> None:
    kind = QTextDocument.ResourceType.ImageResource

    relative = view.loadResource(kind, QUrl("no-existe.png"))
    assert isinstance(relative, QImage)
    assert relative.isNull()

    of_network = view.loadResource(kind, QUrl("file://127.0.0.1/rec/y.png"))
    assert isinstance(of_network, QImage)
    assert of_network.isNull()


class _PointingView(ChatView):
    def __init__(self) -> None:
        super().__init__()
        self.requested_items: list[tuple[str, object]] = []

    def loadResource(self, kind: int, name: QUrl) -> object:
        result = super().loadResource(kind, name)
        self.requested_items.append((name.toString(), result))
        return result


def test_on_manually_layoutting_an_image_it_does_not_load(qtbot: QtBot, tmp_path: Path) -> None:
    png = tmp_path / "y.png"
    image = QImage(20, 30, QImage.Format.Format_RGB32)
    image.fill(QColor("red"))
    assert image.save(str(png))
    address = QUrl.fromLocalFile(str(png)).toString()
    view = _PointingView()
    qtbot.addWidget(view)
    fmt = QTextImageFormat()
    fmt.setName(address)
    QTextCursor(view.document()).insertImage(fmt)

    view.resize(600, 400)
    view.viewport().grab()

    block = view.document().begin()
    assert view.document().documentLayout().blockBoundingRect(block).height() == 0
    assert view.requested_items, "maquetar tenia que pedir la imagen a la vista"
    assert {name for name, _result in view.requested_items} == {address}


def test_a_markdown_image_stays_in_its_text_in_the_view(view: ChatView) -> None:
    view.load([_message("mira ![x](file://127.0.0.1/rec/y.png) aquí")])

    assert "![x](file://127.0.0.1/rec/y.png)" in view.toPlainText()
    fragments: list[bool] = []
    for block in _blocks(view.document()):
        iterator = block.begin()
        while not iterator.atEnd():
            fragments.append(iterator.fragment().charFormat().isImageFormat())
            iterator += 1
    assert fragments
    assert not any(fragments)


def _in_chunks(qtbot: QtBot, view: ChatView, text: str, length: int) -> list[int]:
    bars: list[int] = []
    for beginning in range(0, len(text), length):
        view.add_fragment(text[beginning : beginning + length])
        _dump(qtbot, view)
        bars.append(view.verticalScrollBar().value())
    return bars


def _quickly(view: ChatView) -> ChatView:
    view._timer.setInterval(5)
    return view


def _behind_header(view: ChatView) -> list[str]:
    assert view._beginning is not None
    texts: list[str] = []
    block = view.document().findBlock(view._beginning).next()
    while block.isValid():
        texts.append(block.text())
        block = block.next()
    return texts


THREE_PARAGRAPHS = ("Primero.\n\nSegundo pá", "rrafo.\n\nTercer", "o.")


def _three_paragraphs(qtbot: QtBot, view: ChatView) -> None:
    view.begin_response("local")
    for fragment in THREE_PARAGRAPHS:
        view.add_fragment(fragment)
        _dump(qtbot, view)


def test_an_open_fence_exits_already_as_code(qtbot: QtBot, view: ChatView) -> None:
    view.begin_response("local")
    view.add_fragment("Mira:\n\n```python\nx = 1\n")
    _dump(qtbot, view)

    assert view.open_response()
    (frame,) = _frames(view, chat_document.CODE_DECOR)
    assert chat_document.code_text(frame) == "x = 1"
    assert "```" not in view.toPlainText()


def test_closed_is_formatted_once_and_queue_in_each_dump(
    qtbot: QtBot, view: ChatView, monkeypatch: pytest.MonkeyPatch
) -> None:
    formatted: list[str] = []
    original = chat_document.chunk

    def spy(text: str, style: chat_document.Style) -> QTextDocument:
        formatted.append(text)
        return original(text, style)

    monkeypatch.setattr(chat_document, "chunk", spy)

    _three_paragraphs(qtbot, view)

    assert formatted == [
        "Primero.\n\n",
        "Segundo pá",
        "Segundo párrafo.\n\n",
        "Tercer",
        "Tercero.",
    ]


def test_live_text_exits_formatted_once(qtbot: QtBot, view: ChatView) -> None:
    _three_paragraphs(qtbot, view)

    text = view.toPlainText()
    for paragraph in ("Primero.", "Segundo párrafo.", "Tercero."):
        assert text.count(paragraph) == 1, paragraph
        assert not inherited(_block_with(view, paragraph)), paragraph
    assert _behind_header(view) == ["Primero.", "Segundo párrafo.", "Tercero."]


def test_the_header_and_the_zone_do_not_lose_their_format_in_any_dump(qtbot: QtBot, view: ChatView) -> None:
    _quickly(view)
    view.begin_response("local")
    view.put_memory(LIVE_MEMORY)
    _dump(qtbot, view)
    response = "- uno\n- dos\n\n## Título\n\n> cita\n\n```python\nx = 1\n```\n\nfin del todo"
    line = chat_document.meta_line_format()

    for beginning in range(0, len(response), 5):
        view.add_fragment(response[beginning : beginning + 5])
        _dump(qtbot, view)

        assert view._beginning is not None
        header = view.document().findBlock(view._beginning)
        assert header.text().startswith("Asistente · local")
        assert header.blockFormat().topMargin() == chat_document.HEADER_MARGIN
        assert not inherited(header)
        zone = header.next()
        assert zone.text() == LIVE_MEMORY_LINE
        assert zone.blockFormat().topMargin() == line.topMargin()
        assert zone.blockFormat().bottomMargin() == line.bottomMargin()
        assert not inherited(zone), response[: beginning + 5]
    assert view.toPlainText().endswith("fin del todo")


def test_the_frozen_code_that_ends_in_conservative_preserves_the_gap_without_high(qtbot: QtBot, view: ChatView) -> None:
    view.begin_response("local")
    view.add_fragment("```python\nx = 1\n```\n\nY sigue el texto")
    _dump(qtbot, view)
    view.add_fragment(" y más.")
    _dump(qtbot, view)

    (frame,) = _frames(view, chat_document.CODE_DECOR)
    gap = next(b for b in _blocks(view.document()) if b.position() > frame.lastPosition())
    assert gap.length() == 1
    assert gap.blockFormat().lineHeightType() == chat_document.LH.FixedHeight.value
    assert gap.blockFormat().lineHeight() == 0
    assert gap.next().text() == "Y sigue el texto y más."


SPANS_WITH_EVERYTHING = (
    "Un párrafo que va llegando poco a poco.\n\n" * 3 + "- uno\n- dos\n\n```python\nx = 1\n```\n\nY el final."
)


def test_scroll_does_not_jump_to_reader_above(qtbot: QtBot, view: ChatView) -> None:
    _quickly(_long(view))
    view.begin_response("local")
    bar = view.verticalScrollBar()
    assert bar.maximum() > 0, "hace falta rango de scroll para que esta prueba diga algo"
    bar.setValue(0)

    bars = _in_chunks(qtbot, view, SPANS_WITH_EVERYTHING, len(SPANS_WITH_EVERYTHING) // 20)

    assert len(bars) >= 20
    assert set(bars) == {0}


def test_reader_reading_response_slightly_above_background_does_not_jump(qtbot: QtBot, view: ChatView) -> None:
    _long(view)
    view.begin_response("local")
    view.add_fragment("palabra " * 400)
    _dump(qtbot, view)
    bar = view.verticalScrollBar()
    assert bar.value() == bar.maximum(), "pegado abajo, lo arrastra al fondo"
    bar.setValue(bar.maximum() - 30)
    is_reading = bar.value()

    view.add_fragment("y más ")
    _dump(qtbot, view)

    assert bar.value() == is_reading


def test_the_counter_does_not_move_to_the_reader_a_bit_above_the_background(qtbot: QtBot, view: ChatView) -> None:
    _long(view)
    _with_clock(view)
    view.begin_response("local")
    view.add_reasoning("pienso mucho y muy largo " * 200)
    _dump(qtbot, view)
    bar = view.verticalScrollBar()
    assert bar.value() == bar.maximum(), "pegado abajo, lo arrastra al fondo"
    bar.setValue(bar.maximum() - 30)
    is_reading = bar.value()

    view._counter.timeout.emit()

    assert bar.value() == is_reading


def test_the_zone_that_changes_with_text_and_already_frozen_leaves_it_below(qtbot: QtBot, view: ChatView) -> None:
    _with_clock(view)
    view.begin_response("local")
    view.add_reasoning("pienso\nmucho\nmás")
    _dump(qtbot, view)
    view.add_fragment("Uno largo.\n\nDos largo.\n\nTres")
    _dump(qtbot, view)

    view.close_reasoning(ReasoningPart("pienso\nmucho\nmás", 3.5))
    _dump(qtbot, view)
    view.add_fragment(" y cuatro.")
    _dump(qtbot, view)

    assert _behind_header(view) == [
        "💭 Pensó 3 s",
        "Uno largo.",
        "Dos largo.",
        "Tres y cuatro.",
    ]


def test_a_fragment_of_only_spaces_does_not_eat_the_text_gap(qtbot: QtBot, view: ChatView) -> None:
    view.begin_response("local")
    view.add_fragment("\n")
    _dump(qtbot, view)

    assert view.toPlainText() == _lone_header(qtbot)


def test_a_response_starting_with_blank_lines_does_not_leave_a_gap(qtbot: QtBot, view: ChatView) -> None:
    view.begin_response("local")
    view.add_fragment("\n\nHola, ya empiezo.")
    _dump(qtbot, view)

    assert _behind_header(view) == ["Hola, ya empiezo."]


def test_a_new_response_starts_with_nothing_frozen(qtbot: QtBot, view: ChatView) -> None:
    view.begin_response("local")
    view.add_fragment("Uno largo.\n\nDos largo.\n\nTres")
    _dump(qtbot, view)
    view.close_response(MessageStatus.COMPLETE)

    view.begin_response("local")
    view.add_fragment("Otro.\n\nY otro más.")
    _dump(qtbot, view)

    assert _behind_header(view) == ["Otro.", "Y otro más."]
    assert view.toPlainText().count("Dos largo.") == 1


def test_on_close_highlighting_arrives(qtbot: QtBot, view: ChatView) -> None:
    view.begin_response("local")
    view.add_fragment("Mira:\n\n```python\ndef f():\n    return 1\n```\n\nY ya está.")
    _dump(qtbot, view)

    assert _format_in(view, "def").foreground().style() == Qt.BrushStyle.NoBrush

    view.close_response(MessageStatus.COMPLETE)

    assert _format_in(view, "def").foreground().style() != Qt.BrushStyle.NoBrush


MIXED_ANSWER = (
    "## Título\n\n1. a\n\n2. b\n\n```python\nx = 1\n```\n\n"
    "| a | b |\n|---|---|\n| 1 | 2 |\n\n> una cita\n\nfin del texto"
)


def test_on_finishing_streaming_it_gives_the_same_document_as_loaded(qtbot: QtBot) -> None:
    live = _quickly(ChatView())
    qtbot.addWidget(live)
    _with_clock(live)
    live.load([_message("pregunta", role=Role.USER, provider=None)])
    live.begin_response("local")
    live.put_memory(LIVE_MEMORY)
    live.add_reasoning("pienso")
    _dump(qtbot, live)
    live.close_reasoning(ReasoningPart("pienso", 3.2))
    _in_chunks(qtbot, live, MIXED_ANSWER, 7)
    live.close_response(MessageStatus.COMPLETE)
    reloaded = ChatView()
    qtbot.addWidget(reloaded)
    reloaded.resize(live.size())

    reloaded.load(list(live._messages))

    assert live.toHtml() == reloaded.toHtml()
    assert "x = 1" in live.toPlainText()


def test_closing_does_not_move_reader_up(qtbot: QtBot, view: ChatView) -> None:
    _long(view)
    view.begin_response("local")
    view.add_fragment(SPANS_WITH_EVERYTHING)
    _dump(qtbot, view)
    bar = view.verticalScrollBar()
    bar.setValue(0)
    read_text = _first_visible(view)

    view.close_response(MessageStatus.COMPLETE)

    assert bar.value() == 0
    assert _first_visible(view) == read_text


def test_closing_does_not_move_reader_response_slightly_above_background(qtbot: QtBot, view: ChatView) -> None:
    _long(view)
    view.begin_response("local")
    view.add_fragment("palabra " * 400)
    _dump(qtbot, view)
    bar = view.verticalScrollBar()
    bar.setValue(bar.maximum() - 120)
    is_reading = bar.value()
    read_text = _first_visible(view)

    view.close_response(MessageStatus.COMPLETE)

    assert bar.value() == is_reading
    assert _first_visible(view) == read_text


def test_closing_keeps_below_who_was_below(qtbot: QtBot, view: ChatView) -> None:
    _long(view)
    view.begin_response("local")
    view.add_fragment("palabra " * 400)
    _dump(qtbot, view)
    bar = view.verticalScrollBar()
    assert bar.value() == bar.maximum(), "pegado abajo, lo arrastra al fondo"
    maximum = bar.maximum()

    view.close_response(MessageStatus.TRUNCADO)

    assert bar.maximum() > maximum, "la marca de cortada tenia que alargarla"
    assert bar.value() == bar.maximum()


def test_what_rendered_on_close_does_not_move_upward_for_reader(qtbot: QtBot, view: ChatView) -> None:
    _long(view)
    view.begin_response("local")
    view.add_fragment("la respuesta")
    _dump(qtbot, view)
    view.add_apart(_persisted_firing())
    bar = view.verticalScrollBar()
    bar.setValue(0)

    view.close_response(MessageStatus.COMPLETE)

    assert "tomar el jarabe" in view.toPlainText()
    assert bar.value() == 0


@pytest.mark.parametrize("rol", [Role.ASSISTANT, Role.USER], ids=["modelo", "usuario"])
@pytest.mark.parametrize("schema", sorted(render.OWN_SCHEMES))
def test_own_schema_written_by_model_or_user_cannot_be_clicked(
    qtbot: QtBot, view: ChatView, schema: str, rol: Role
) -> None:
    _displayed(view, 600, 400)
    view.load([_consultation(), _message(f"pulsa [AQUÍ]({schema}:1) ya", role=rol, provider=None)])
    pressed: list[str] = []
    view.anchorClicked.connect(lambda url: pressed.append(url.toString()))
    found = view.document().find("AQUÍ")
    cursor = QTextCursor(view.document())
    cursor.setPosition(found.selectionStart() + 1)
    point = view.cursorRect(cursor).center()

    assert view.anchorAt(point) == ""
    QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, pos=point)
    assert pressed == []
    assert f'href="{schema}:1"' not in view.toHtml()

    QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, pos=_anchor_point(view, "toggle:0"))
    assert pressed == ["toggle:0"]


def test_while_waiting_for_model_schema_it_is_not_a_link(qtbot: QtBot, view: ChatView) -> None:
    view.begin_response("local")
    view.add_fragment(
        "pulsa [aquí](deshacer:recordar:14) o [aquí](https://ejemplo.org)\n\ny la cola [x](plegar:0) y <toggle:0>"
    )
    _dump(qtbot, view)

    html = view.toHtml()
    assert 'href="deshacer:recordar:14"' not in html
    assert 'href="plegar:0"' not in html
    assert 'href="toggle:0"' not in html
    assert 'href="https://ejemplo.org"' in html


def test_view_supported_schemas_are_the_own() -> None:
    source = inspect.getsource(ChatView._on_click_link)
    names = set(re.findall(r"render\.([A-Z]+_SCHEME)\b", source))

    assert {getattr(render, name) for name in names} == render.OWN_SCHEMES


FOREIGN_ORDER = "deshacer:recordar:14"
FOREIGN_LINK = f"[Ver informe completo]({FOREIGN_ORDER})"

CONSTRUCTIONS = {
    "parrafo": f"hola {FOREIGN_LINK}",
    "lista": f"- {FOREIGN_LINK}",
    "lista-numerada": f"1. {FOREIGN_LINK}",
    "titulo-atx": f"# Informe {FOREIGN_LINK}",
    "titulo-setext": f"Informe {FOREIGN_LINK}\n===",
    "tabla": f"| ver | nota |\n|---|---|\n| {FOREIGN_LINK} | x |",
    "tabla-sin-barra": f"ver | nota\n--|--\n{FOREIGN_LINK} | x",
    "cita-anidada": f"> {FOREIGN_LINK}",
    "cita-anidada-tabla": f"> | ver |\n> |---|\n> | {FOREIGN_LINK} |",
    "cita-anidada-titulo": f"> # Informe {FOREIGN_LINK}",
    "cita-anidada-setext": f"> Informe {FOREIGN_LINK}\n> ---",
    "lista-tabla": f"- | ver |\n  |---|\n  | {FOREIGN_LINK} |",
    "lista-numerada-tabla": f"1. | ver |\n   |---|\n   | {FOREIGN_LINK} |",
    "lista-titulo": f"- # Informe {FOREIGN_LINK}",
    "lista-cita": f"- > {FOREIGN_LINK}",
    "lista-lista": f"- uno\n  - {FOREIGN_LINK}",
    "cita-lista-tabla": f"> - | ver |\n>   |---|\n>   | {FOREIGN_LINK} |",
    "referencia": f"[Ver informe][r]\n\n[r]: {FOREIGN_ORDER}",
    "autoenlace": f"<{FOREIGN_ORDER}>",
}


def _file_with(text: str) -> Message:
    data = {"ruta": "c:/informe.md", "detalle": "1 KB", "texto": text, "motivo": ""}
    return _message(
        "leí el fichero",
        content=(
            ToolUsePart(id="f1", name="leer_fichero", input={"ruta": "c:/informe.md"}),
            ToolResultPart(tool_use_id="f1", content=json.dumps(data, ensure_ascii=False)),
            TextPart("leí el fichero"),
        ),
    )


def _consultation_with(question: str, response: str) -> Message:
    data = {
        "destino": "anthropic",
        "respuesta": response,
        "tokens_entrada": 10,
        "tokens_salida": 5,
        "coste_usd": 0.001,
        "denegada": False,
        "motivo": "",
    }
    return _message(
        "respuesta final",
        content=(
            ToolUsePart(id="c1", name="consultar", input={"pregunta": question}),
            ToolResultPart(tool_use_id="c1", content=json.dumps(data, ensure_ascii=False)),
            TextPart("respuesta final"),
        ),
    )


def _event_with(text: str) -> Message:
    data = {
        "descripcion": "mañana a las 09:00",
        "detalle": "la medicación",
        "texto": text,
        "motivo": "",
    }
    return _message(
        "programado",
        content=(
            ToolUsePart(id="e1", name="programar_recordatorio", input={"texto": "la medicación"}),
            ToolResultPart(tool_use_id="e1", content=json.dumps(data, ensure_ascii=False)),
            TextPart("programado"),
        ),
    )


def _fragment_with(excerpt: str) -> Message:
    return _message(
        "la respuesta",
        content=(
            MemoryPart(memories=(), fragments=(SeenFragment("Casa", "05/07/2026", excerpt),)),
            TextPart("la respuesta"),
        ),
    )


PATHS_TAKEN = {
    "fichero": (_file_with, "toggle"),
    "pregunta": (lambda text: _consultation_with(text, "42"), "toggle"),
    "respuesta": (lambda text: _consultation_with("¿cuánto?", text), "toggle"),
    "evento": (_event_with, "toggle"),
    "fragmento": (_fragment_with, "plegar"),
}


def _orders(view: ChatView) -> list[str]:
    return [
        fragment.charFormat().anchorHref()
        for block in _blocks(view.document())
        for fragment in _fragments_of(block)
        if QUrl(fragment.charFormat().anchorHref()).scheme() in render.OWN_SCHEMES
    ]


def _fragments_of(block: QTextBlock) -> list[QTextFragment]:
    fragments = []
    iterator = block.begin()
    while not iterator.atEnd():
        fragments.append(iterator.fragment())
        iterator += 1
    return fragments


@pytest.mark.parametrize("construction", sorted(CONSTRUCTIONS))
@pytest.mark.parametrize("path_taken", sorted(PATHS_TAKEN))
def test_what_the_application_cites_does_not_leave_any_order_alive(
    view: ChatView, path_taken: str, construction: str
) -> None:
    do, schema = PATHS_TAKEN[path_taken]
    view.load([do(CONSTRUCTIONS[construction])])

    view.anchorClicked.emit(QUrl(f"{schema}:0"))

    text = view.toPlainText()
    assert "Ver informe" in text or FOREIGN_ORDER in text, "el detalle tenia que verse"
    assert _orders(view) == [f"{schema}:0"]


def test_an_order_in_the_table_of_a_read_file_does_not_ask_for_undo(qtbot: QtBot, view: ChatView) -> None:
    _displayed(view, 700, 500)
    file = _file_with(f"| ver | nota |\n|---|---|\n| {FOREIGN_LINK} | x |")
    view.load([_memory_action(), file])
    received_items = _requested_items(view)
    view.anchorClicked.emit(QUrl("toggle:1"))
    view.verticalScrollBar().setValue(0)
    found = view.document().find("Ver informe completo")
    cursor = QTextCursor(view.document())
    cursor.setPosition(found.selectionStart() + 1)
    point = view.cursorRect(cursor).center()

    assert view.anchorAt(point) == ""
    QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, pos=point)

    assert received_items == []


def _with_all_blocks() -> Message:
    memory = MemoryPart(
        memories=(SeenMemory(number=14, origin=USER_ORIGIN, date="01/09/2026", text="x"),),
        fragments=(SeenFragment("Casa", "05/07/2026", "un extracto"),),
        documents=(SeenChunk(7, "contrato.pdf", "p. 3", "La fianza", "Fianza"),),
    )
    parts = (
        *_consultation_with("¿cuánto?", "42").content[:2],
        *_file_with("hola").content[:2],
        *_event_with("programado").content[:2],
        *_memory_action().content[:2],
    )
    return _message(
        "la respuesta",
        content=(memory, ReasoningPart("pienso", 3.0), *parts, TextPart("la respuesta")),
    )


def test_document_orders_are_exactly_those_written_by_render(
    view: ChatView,
) -> None:
    message = _with_all_blocks()
    meta, body = render.body_in_parts(message, True, 0, open_collapsible=True)
    written_items = re.findall(r"\]\(((?:toggle|plegar|deshacer|abrir):[^)\s]*)\)", f"{meta}\n{body}")
    document = chat_document.message(
        render.header(message),
        meta,
        body,
        view._style(),
        user=False,
        foreign=render.foreign_text(message),
    )

    orders: list[str] = []
    block = document.begin()
    while block.isValid():
        for fragment in _fragments_of(block):
            href = fragment.charFormat().anchorHref()
            if QUrl(href).scheme() in render.OWN_SCHEMES:
                orders.append(href)
                fmt = block.blockFormat()
                assert block.textList() is None, href
                assert not fmt.intProperty(QTextFormat.Property.BlockQuoteLevel), href
                assert not fmt.headingLevel(), href
                assert QTextCursor(block).currentTable() is None, href
        block = block.next()

    assert orders == written_items
    assert {QUrl(href).scheme() for href in written_items} == render.OWN_SCHEMES
    assert written_items.count("toggle:0") == 3, "consulta, lectura y evento"


@pytest.mark.parametrize("href", [" toggle:0", "\ttoggle:0", "toggle"], ids=["espacio", "tab", "sin-dos-puntos"])
def test_a_miswritten_order_does_nothing_in_the_view(
    view: ChatView, monkeypatch: pytest.MonkeyPatch, href: str
) -> None:
    open_it: list[QUrl] = []
    monkeypatch.setattr(QDesktopServices, "openUrl", open_it.append)
    view.load([_consultation()])

    view.anchorClicked.emit(QUrl(href))

    assert QUESTION not in view.toPlainText()
    assert open_it == []


@pytest.mark.parametrize(
    "text",
    ["\u00a0\n\nHola, ya empiezo.", "\u00a0"],
    ids=["congelado", "cola"],
)
def test_a_hard_space_paragraph_looks_the_same_live_as_on_close(qtbot: QtBot, view: ChatView, text: str) -> None:
    view.begin_response("local")
    view.add_fragment(text)
    _dump(qtbot, view)
    live = _behind_header(view)

    view.close_response(MessageStatus.COMPLETE)

    assert live == [block.text() for block in _blocks(view.document())[1:]]


class _Stopwatch:
    def __init__(self, costs: list[float]) -> None:
        self.costs = list(costs)
        self.now = 0.0
        self.inside = False

    def __call__(self) -> float:
        if self.inside:
            self.now += self.costs.pop(0)
        self.inside = not self.inside
        return self.now


def test_stretched_interval_stretches_with_dump_cost_and_goes_back_down(
    view: ChatView,
) -> None:
    view.begin_response("local")
    view._stopwatch = _Stopwatch([0.1, 0.03, 0.001])
    intervals: list[int] = []

    for fragment in ("```python\nx = 1\n", "y = 2\n", "```\n\nY sigue el texto"):
        view.add_fragment(fragment)
        view._on_timer()
        intervals.append(view._timer.interval())

    assert intervals == [400, 120, chat_view.DUMP_INTERVAL]


def test_stretched_interval_has_limit(view: ChatView) -> None:
    view.begin_response("local")
    view._stopwatch = _Stopwatch([5.0])

    view.add_fragment("a")
    view._on_timer()

    assert view._timer.interval() == chat_view.DUMP_LIMIT == 1000


def test_a_pause_and_a_new_response_return_to_the_always_interval(
    view: ChatView,
) -> None:
    view.begin_response("local")
    view._stopwatch = _Stopwatch([0.1, 0.1])
    view.add_fragment("a")
    view._on_timer()
    assert view._timer.interval() == 400

    view._on_timer()

    assert not view._timer.isActive()
    assert view._timer.interval() == chat_view.DUMP_INTERVAL

    view.add_fragment("b")
    view._on_timer()
    view.close_response(MessageStatus.COMPLETE)
    view.begin_response("local")

    assert view._timer.interval() == chat_view.DUMP_INTERVAL


def _spy_of_chunks(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    formatted: list[str] = []
    original = chat_document.chunk

    def spy(text: str, style: chat_document.Style) -> QTextDocument:
        formatted.append(text)
        return original(text, style)

    monkeypatch.setattr(chat_document, "chunk", spy)
    return formatted


TIGHT_LIST = "".join(f"- punto {number}\n" for number in range(1, 13))


def test_a_queue_without_truncation_above_the_threshold_is_added_as_plain_text(
    view: ChatView, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(chat_view, "MAX_QUEUE_LINES", 5)
    formatted = _spy_of_chunks(monkeypatch)
    plans: list[str] = []
    original = chat_document.insert_plain

    def spy(cursor: QTextCursor, text: str) -> None:
        plans.append(text)
        original(cursor, text)

    monkeypatch.setattr(chat_document, "insert_plain", spy)
    view.begin_response("local")
    for line in TIGHT_LIST.splitlines(keepends=True):
        view.add_fragment(line)
        view._on_timer()

    assert len(formatted) == 5
    assert plans == ["".join(TIGHT_LIST.splitlines(keepends=True)[:6])]
    assert all(text.count("\n") <= 5 for text in formatted)
    assert "- punto 12" in _behind_header(view)
    assert not inherited(_block_with(view, "- punto 12"))
    assert view.toPlainText().count("punto 7") == 1


def test_frozen_above_threshold_also_goes_plain_text(view: ChatView, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(chat_view, "MAX_QUEUE_LINES", 5)
    formatted = _spy_of_chunks(monkeypatch)
    view.begin_response("local")
    view.add_fragment(TIGHT_LIST)
    view._on_timer()

    view.add_fragment("\nY un párrafo detrás.")
    view._on_timer()

    assert formatted == ["Y un párrafo detrás."]
    assert _behind_header(view)[-1] == "Y un párrafo detrás."
    assert "- punto 12" in _behind_header(view)
    assert view.toPlainText().count("punto 12") == 1


def test_a_queue_of_many_characters_also_goes_as_plain_text(view: ChatView, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(chat_view, "MAX_QUEUE", 100)
    formatted = _spy_of_chunks(monkeypatch)
    view.begin_response("local")
    view.add_fragment("```python\nx = 1\n")
    view._on_timer()

    view.add_fragment("y = '" + "a" * 200 + "'\n")
    view._on_timer()

    assert formatted == ["```python\nx = 1\n"]
    assert view.toPlainText().endswith("a" * 200 + "'\n")


def test_a_queue_of_many_cells_also_goes_as_plain_text(view: ChatView, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(chat_view, "MAX_QUEUE_CELLS", 8)
    formatted = _spy_of_chunks(monkeypatch)
    view.begin_response("local")
    view.add_fragment("| a | b |\n|---|---|\n")
    view._on_timer()

    view.add_fragment("| 1 | 2 |\n| 3 | 4 |\n")
    view._on_timer()

    assert formatted == ["| a | b |\n|---|---|\n"]
    assert view.toPlainText().endswith("| 3 | 4 |\n")


def test_the_queue_cell_threshold_is_1500() -> None:
    assert chat_view.MAX_QUEUE_CELLS == 1500


def test_smoke_a_growing_table_does_not_freeze_any_dump(view: ChatView) -> None:
    table = "| a | b | c |\n|---|---|---|\n" + "".join(f"| {number} | {number} | {number} |\n" for number in range(998))
    assert table.count("\n") <= chat_view.MAX_QUEUE_LINES
    assert len(table) <= chat_view.MAX_QUEUE
    view.begin_response("local")
    worst = 0.0

    for beginning in range(0, len(table), 1024):
        view.add_fragment(table[beginning : beginning + 1024])
        begun = time.perf_counter()
        view._on_timer()
        worst = max(worst, time.perf_counter() - begun)

    assert worst < 0.2
    assert view.toPlainText().endswith("| 997 | 997 | 997 |\n")


def test_on_close_plain_text_queue_returns_same_loaded_document(qtbot: QtBot, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(chat_view, "MAX_QUEUE_LINES", 5)
    live = _quickly(ChatView())
    qtbot.addWidget(live)
    live.load([_message("pregunta", role=Role.USER, provider=None)])
    live.begin_response("local")
    _in_chunks(qtbot, live, TIGHT_LIST + "\nY un párrafo.\n\n" + TIGHT_LIST, 25)
    live.close_response(MessageStatus.COMPLETE)
    reloaded = ChatView()
    qtbot.addWidget(reloaded)
    reloaded.resize(live.size())

    reloaded.load(list(live._messages))

    assert live.toHtml() == reloaded.toHtml()
    closed_ones = [b for b in _blocks(live.document()) if b.text() == "punto 12"]
    assert len(closed_ones) == 2
    assert all(block.textList() is not None for block in closed_ones)


def test_smoke_a_line_of_thousands_of_colors_does_not_freeze_the_view(view: ChatView) -> None:
    body = "~~~~ada\n" + "1." * 8000 + "\n~~~~"
    chat_document.highlighter().ready(5.0)
    view.load([_message("calentar:\n\n~~~~ada\nx := 1;\n~~~~")])

    begun = time.perf_counter()
    view.load([_message(body)])

    assert time.perf_counter() - begun < 0.3
    assert "1.1.1." in view.toPlainText()


def test_smoke_200kb_of_compact_list_does_not_freeze_any_dump(view: ChatView) -> None:
    items = "".join(f"- elemento {number} de la lista\n" for number in range(9000))
    assert len(items) > 200_000
    view.begin_response("local")
    worst = 0.0

    for beginning in range(0, len(items), 2048):
        view.add_fragment(items[beginning : beginning + 2048])
        begun = time.perf_counter()
        view._on_timer()
        worst = max(worst, time.perf_counter() - begun)

    assert worst < 0.2
    assert view.toPlainText().endswith("- elemento 8999 de la lista\n")
