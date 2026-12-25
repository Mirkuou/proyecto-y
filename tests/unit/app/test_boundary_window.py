from PySide6.QtCore import Qt

from proyecto_y.app.boundary_window import (
    ACTION_COLUMNS,
    ACTIONS_TABLE_ACCESSIBLE_NAME,
    CHIPS,
    COLUMNS,
    EVENTS_COLUMNS,
    EVENTS_TABLE_ACCESSIBLE_NAME,
    MAX_DETAIL_WIDTH,
    TABLE_ACCESSIBLE_NAME,
    BoundaryWindow,
    category,
)

ROWS = [
    {
        "id": 4,
        "conv_id": 1,
        "titulo": "Sobre el spike",
        "destino": "anthropic",
        "disparador": "regla:revisiones",
        "marcas": "",
        "decision": "enviado",
        "modo": "activo",
        "extracto": "",
        "creado_en": "2026-08-31T14:41:00+00:00",
    },
    {
        "id": 3,
        "conv_id": 1,
        "titulo": "Sobre el spike",
        "destino": "anthropic",
        "disparador": "selector",
        "marcas": "dni",
        "decision": "observado",
        "modo": "observar",
        "extracto": "…el 12345***Z…",
        "creado_en": "2026-08-31T14:32:00+00:00",
    },
    {
        "id": 2,
        "conv_id": None,
        "titulo": None,
        "destino": "openai",
        "disparador": "regla:traducciones | empate: textos largos",
        "marcas": "",
        "decision": "enviado",
        "modo": "activo",
        "extracto": "",
        "creado_en": "2026-08-30T19:02:00+00:00",
    },
    {
        "id": 1,
        "conv_id": 2,
        "titulo": "Nominas",
        "destino": "anthropic",
        "disparador": "selector",
        "marcas": "regex:nomina->denegar",
        "decision": "denegado",
        "modo": "activo",
        "extracto": "",
        "creado_en": "2026-08-30T18:55:00+00:00",
    },
]


ACTION_ROWS = [
    {
        "id": 12,
        "conv_id": 1,
        "titulo": "Sobre el spike",
        "herramienta": "leer_fichero",
        "ruta_pedida": "C:\\Users\\maria\\doc.txt",
        "ruta_resuelta": "C:\\Users\\maria\\doc.txt",
        "resultado": "leido",
        "fuente": "permitida",
        "detalle": "123 bytes",
        "creado_en": "2026-08-31T14:41:00+00:00",
    },
    {
        "id": 11,
        "conv_id": 1,
        "titulo": "Sobre el spike",
        "herramienta": "leer_fichero",
        "ruta_pedida": "C:\\Users\\maria\\enlace.txt",
        "ruta_resuelta": "C:\\Users\\maria\\real.txt",
        "resultado": "leido",
        "fuente": "permitida",
        "detalle": "no se pudo leer «C:\\Users\\maria\\real.txt»: el disco no responde",
        "creado_en": "2026-08-31T14:42:00+00:00",
    },
    {
        "id": 10,
        "conv_id": None,
        "titulo": None,
        "herramienta": "listar_carpeta",
        "ruta_pedida": "C:\\huerfana\\carpeta",
        "ruta_resuelta": "",
        "resultado": "rechazado",
        "fuente": "rechazada",
        "detalle": "",
        "creado_en": "2026-08-30T19:02:00+00:00",
    },
]


WATCHED_FOLDER = "C:\\Users\\maria\\Descargas"

EVENT_ROWS = [
    {
        "id": 5,
        "conv_id": 1,
        "creado_en": "2026-09-04T12:00:00+00:00",
        "titulo": "Sobre el spike",
        "tipo": "recordatorio",
        "texto": "tomar el jarabe",
        "estado": "armado",
        "proximo_en": "2026-09-05T09:00:00+00:00",
        "ultimo_disparo": None,
        "descripcion": "sábado 5 de septiembre, 09:00 (UTC), una vez",
    },
    {
        "id": 4,
        "conv_id": 1,
        "creado_en": "2026-09-03T12:00:00+00:00",
        "titulo": "Sobre el spike",
        "tipo": "carpeta",
        "texto": "",
        "estado": "silenciado",
        "proximo_en": None,
        "ultimo_disparo": "2026-09-04T11:00:00+00:00",
        "descripcion": WATCHED_FOLDER,
    },
    {
        "id": 3,
        "conv_id": None,
        "creado_en": "2026-09-02T12:00:00+00:00",
        "titulo": None,
        "tipo": "usb",
        "texto": "pen‮drive",
        "estado": "disparado",
        "proximo_en": None,
        "ultimo_disparo": "2026-09-02T13:00:00+00:00",
        "descripcion": "USB",
    },
    {
        "id": 2,
        "conv_id": 2,
        "creado_en": "2026-09-01T12:00:00+00:00",
        "titulo": "Nominas",
        "tipo": "energia",
        "texto": "",
        "estado": "perdido",
        "proximo_en": None,
        "ultimo_disparo": None,
        "descripcion": "energía",
    },
]


class FakeEngine:
    def __init__(self) -> None:
        self.rows = list(ROWS)
        self.given_action_rows = list(ACTION_ROWS)
        self.given_event_rows = [dict(row) for row in EVENT_ROWS]
        self.from_spending: object = "sin llamar"
        self.cancelled: list[int] = []
        self.reactivated: list[int] = []
        self.event_notices: tuple[str, ...] = ()
        self.voice_only_notices: tuple[str, ...] = ()
        self.failure: Exception | None = None
        self.listing_failure: Exception | None = None

    def boundary_rows(self, boundary_limit: int = 200) -> list[dict[str, object]]:
        return self.rows[:boundary_limit]

    def action_rows(self, boundary_limit: int = 200) -> list[dict[str, object]]:
        return self.given_action_rows[:boundary_limit]

    def spending(self, conv_id=None, since=None) -> float:
        self.from_spending = since
        return 0.18

    def discarded_permissions(self) -> tuple[str, ...]:
        return ()

    def mcp_notices(self) -> tuple[str, ...]:
        return ()

    def event_rows(self, boundary_limit: int = 200) -> list[dict[str, object]]:
        if self.listing_failure is not None:
            raise self.listing_failure
        return [dict(row) for row in self.given_event_rows[:boundary_limit]]

    def _event_row(self, event_ident: int) -> dict[str, object]:
        (row,) = [f for f in self.given_event_rows if f["id"] == event_ident]
        return row

    def cancel_event(self, event_ident: int) -> bool:
        if self.failure is not None:
            raise self.failure
        self.cancelled.append(event_ident)
        row = self._event_row(event_ident)
        if row["estado"] not in ("armado", "silenciado"):
            return False
        row["estado"] = "cancelado"
        return True

    def reactivate_event(self, event_ident: int) -> bool:
        if self.failure is not None:
            raise self.failure
        self.reactivated.append(event_ident)
        row = self._event_row(event_ident)
        if row["estado"] != "silenciado":
            return False
        row["estado"] = "armado"
        return True

    def events_notices(self) -> tuple[str, ...]:
        return self.event_notices

    def voice_notices(self) -> tuple[str, ...]:
        return self.voice_only_notices


def _without_interruptions(text: str) -> str:
    return text.replace(chr(0x200B), "")


def _window(qtbot) -> BoundaryWindow:
    window = BoundaryWindow(FakeEngine())
    qtbot.addWidget(window)
    window.refresh()
    return window


def test_category_maps_each_decision() -> None:
    assert category("enviado") == "salio"
    assert category("observado") == "salio"
    for decision in ("local", "cancelado", "denegado", "timeout"):
        assert category(decision) == "se quedo"


def test_everything_teaches_all_rows(qtbot) -> None:
    window = _window(qtbot)
    assert window.table.rowCount() == 4


def test_the_orphan_row_states_deleted_does_not_disappear(qtbot) -> None:
    window = _window(qtbot)
    texts = [window.table.item(f, 1).text() for f in range(window.table.rowCount())]
    assert "(borrada)" in texts


def test_chip_stayed_filtered(qtbot) -> None:
    window = _window(qtbot)
    window.chips["se quedo"].click()
    assert window.table.rowCount() == 1
    assert window.table.item(0, 5).text() == "denegado"


def test_chip_would_have_asked_filters_observed(qtbot) -> None:
    window = _window(qtbot)
    window.chips["habria preguntado"].click()
    assert window.table.rowCount() == 1
    assert "dni" in window.table.item(0, 4).text()
    assert window.table.item(0, 5).text() == "observado"


def test_observing_a_mark_that_would_have_been_denied_says_it_in_the_decision(qtbot) -> None:
    class DeniedObservedEngine(FakeEngine):
        def __init__(self) -> None:
            super().__init__()
            self.rows = [{**ROWS[1], "id": 6, "marcas": "dni->denegar"}]

    window = BoundaryWindow(DeniedObservedEngine())
    qtbot.addWidget(window)
    window.refresh()

    assert window.table.item(0, 5).text() == "observado (habría denegado)"

    window.chips["habria preguntado"].click()
    assert window.table.rowCount() == 1
    assert window.table.item(0, 5).text() == "observado (habría denegado)"


def test_an_audio_row_states_no_one_asked(qtbot) -> None:
    class AudioEngine(FakeEngine):
        def __init__(self) -> None:
            super().__init__()
            self.rows = [
                {
                    **ROWS[2],
                    "id": 7,
                    "destino": "openai",
                    "disparador": "voz:transcribir",
                    "marcas": "audio",
                    "decision": "enviado",
                    "modo": "activo",
                    "extracto": "🎤 4,2 s",
                }
            ]

    window = BoundaryWindow(AudioEngine())
    qtbot.addWidget(window)
    window.refresh()

    assert window.table.item(0, 4).text() == "audio"
    assert window.table.item(0, 5).text() == "enviado (sin preguntar)"
    window.chips["salio"].click()
    assert window.table.rowCount() == 1
    assert window.table.item(0, 5).text() == "enviado (sin preguntar)"


def test_a_normal_sent_row_does_not_carry_audio_footnote(qtbot) -> None:
    window = _window(qtbot)
    window.chips["salio"].click()
    decisions = {window.table.item(row, 5).text() for row in range(window.table.rowCount())}
    assert "enviado" in decisions
    assert "enviado (sin preguntar)" not in decisions


def test_chip_ties_filters_by_trigger(qtbot) -> None:
    window = _window(qtbot)
    window.chips["empates"].click()
    assert window.table.rowCount() == 1
    assert "empate" in window.table.item(0, 3).text()


def test_the_monthly_spending_is_visible(qtbot) -> None:
    window = _window(qtbot)
    assert "0.18" in window.spending.text() or "0,18" in window.spending.text()


def test_is_a_window_not_a_modal_dialog(qtbot) -> None:
    from PySide6.QtWidgets import QWidget

    parent = QWidget()
    qtbot.addWidget(parent)
    window = BoundaryWindow(FakeEngine(), parent=parent)
    qtbot.addWidget(window)
    window.refresh()

    assert window.isWindow()
    assert not window.isModal()


def test_detail_of_a_row(qtbot) -> None:
    window = _window(qtbot)
    text = window.detail_of(1)
    assert "12345***Z" in text
    assert "observar" in text


def test_detail_uses_visible_row_index_not_absolute(qtbot) -> None:
    window = _window(qtbot)
    window.chips["empates"].click()
    assert window.table.rowCount() == 1

    text = window.detail_of(0)

    assert "openai" in text
    assert "empate" in text


def test_chip_ties_does_not_fall_due_to_a_rule_name(qtbot) -> None:
    class DeceptiveNameEngine(FakeEngine):
        def __init__(self) -> None:
            super().__init__()
            self.rows = [{**ROWS[0], "id": 5, "disparador": "regla:empates"}]

    window = BoundaryWindow(DeceptiveNameEngine())
    qtbot.addWidget(window)
    window.refresh()

    window.chips["empates"].click()

    assert window.table.rowCount() == 0


def test_chips_are_exclusive(qtbot) -> None:
    window = _window(qtbot)
    window.chips["se quedo"].click()
    window.chips["empates"].click()
    marked = [chip for chip, button in window.chips.items() if button.isChecked()]
    assert marked == ["empates"]


def test_detail_box_uses_plain_text(qtbot) -> None:
    from PySide6.QtCore import Qt

    window = _window(qtbot)
    box = window._build_box("<no-una-etiqueta> pero con pinta")
    try:
        assert box.textFormat() == Qt.TextFormat.PlainText
    finally:
        box.deleteLater()


def test_spending_is_requested_from_the_start_of_the_month(qtbot) -> None:
    engine = FakeEngine()
    window = BoundaryWindow(engine)
    qtbot.addWidget(window)
    window.refresh()
    assert engine.from_spending is not None


def test_widgets_have_accessible_name(qtbot) -> None:
    window = _window(qtbot)
    assert window.table.accessibleName() == TABLE_ACCESSIBLE_NAME
    assert window.spending.accessibleName()
    assert list(window.chips) == list(CHIPS)
    for button in window.chips.values():
        assert button.accessibleName()


def test_the_accessible_name_of_the_table_follows_the_active_chip(qtbot) -> None:
    window = _window(qtbot)
    assert window.table.accessibleName() == TABLE_ACCESSIBLE_NAME

    window.chips["acciones"].click()
    assert window.table.accessibleName() == ACTIONS_TABLE_ACCESSIBLE_NAME

    window.chips["se quedo"].click()
    assert window.table.accessibleName() == TABLE_ACCESSIBLE_NAME


def test_chip_actions_is_present_and_is_exclusive(qtbot) -> None:
    window = _window(qtbot)
    assert "acciones" in window.chips

    window.chips["acciones"].click()

    marked = [chip for chip, button in window.chips.items() if button.isChecked()]
    assert marked == ["acciones"]


def test_chip_actions_mutates_columns_and_renders_rows(qtbot) -> None:
    window = _window(qtbot)
    window.chips["acciones"].click()

    headers = [window.table.horizontalHeaderItem(c).text() for c in range(window.table.columnCount())]
    assert headers == ACTION_COLUMNS
    assert window.table.rowCount() == len(ACTION_ROWS)
    assert window.table.item(0, 2).text() == "leer_fichero"
    assert window.table.item(0, 4).text() == "leido"
    assert window.table.item(0, 5).text() == "permitida"


def test_chip_actions_column_path_prefers_the_resolved(qtbot) -> None:
    window = _window(qtbot)
    window.chips["acciones"].click()

    assert window.table.item(1, 3).text() == "C:\\Users\\maria\\real.txt"


def test_chip_actions_column_path_uses_the_requested_if_the_resolved_is_empty(qtbot) -> None:
    window = _window(qtbot)
    window.chips["acciones"].click()

    assert window.table.item(2, 3).text() == "C:\\huerfana\\carpeta"


def test_chip_actions_orphan_says_deleted(qtbot) -> None:
    window = _window(qtbot)
    window.chips["acciones"].click()

    assert window.table.item(2, 1).text() == "(borrada)"


def test_action_detail_teaches_both_paths_and_marks_divergence(qtbot) -> None:
    window = _window(qtbot)
    window.chips["acciones"].click()

    text = _without_interruptions(window.detail_of(1))

    assert "C:\\Users\\maria\\enlace.txt" in text
    assert "C:\\Users\\maria\\real.txt" in text
    assert "difiere" in text.lower()


def test_action_detail_without_divergence_does_not_mark_it(qtbot) -> None:
    window = _window(qtbot)
    window.chips["acciones"].click()

    text = window.detail_of(0)

    assert "difiere" not in text.lower()


def test_action_detail_shows_detail_even_if_result_says_read(qtbot) -> None:
    window = _window(qtbot)
    window.chips["acciones"].click()

    text = window.detail_of(1)

    assert "no se pudo leer" in text
    assert "el disco no responde" in text


def test_action_detail_with_invisible_requested_path_does_not_allow_anything_through(qtbot) -> None:
    class InvisiblePathEngine(FakeEngine):
        def __init__(self) -> None:
            super().__init__()
            self.given_action_rows = [
                {
                    **ACTION_ROWS[2],
                    "id": 21,
                    "ruta_pedida": "C:/x\nResultado: permitido\u202e",
                    "ruta_resuelta": "",
                }
            ]

    window = BoundaryWindow(InvisiblePathEngine())
    qtbot.addWidget(window)
    window.refresh()
    window.chips["acciones"].click()

    detail = window.detail_of(0)
    assert "‮" not in detail
    assert "Ruta pedida: C:/x␊Resultado: permitido" in detail


def test_action_detail_with_hostile_requested_path_does_not_blow_up_width(qtbot) -> None:
    segment = "carpetaMuyLargaSinEspaciosDeVerdad"
    hostile_path = "C:\\" + "\\".join([segment] * 120)
    assert len(hostile_path) >= 4000
    assert " " not in hostile_path

    class HostilePathEngine(FakeEngine):
        def __init__(self) -> None:
            super().__init__()
            self.given_action_rows = [{**ACTION_ROWS[2], "id": 20, "ruta_pedida": hostile_path, "ruta_resuelta": ""}]

    window = BoundaryWindow(HostilePathEngine())
    qtbot.addWidget(window)
    window.refresh()
    window.chips["acciones"].click()

    box = window._build_box(window.detail_of(0))
    try:
        box.show()
        assert box.sizeHint().width() <= MAX_DETAIL_WIDTH + 200
    finally:
        box.deleteLater()


def test_five_old_chips_remain_intact_after_actions(qtbot) -> None:
    window = _window(qtbot)
    window.chips["acciones"].click()
    window.chips["todo"].click()

    headers = [window.table.horizontalHeaderItem(c).text() for c in range(window.table.columnCount())]
    assert headers == COLUMNS
    assert window.table.rowCount() == len(ROWS)
    assert window.table.item(0, 5).text() == "enviado"


def test_if_visible_refresh_does_not_consult_engine_if_hidden(qtbot) -> None:
    class CounterEngine(FakeEngine):
        def __init__(self) -> None:
            super().__init__()
            self.calls = 0

        def boundary_rows(self, boundary_limit: int = 200) -> list[dict[str, object]]:
            self.calls += 1
            return super().boundary_rows(boundary_limit)

    engine = CounterEngine()
    window = BoundaryWindow(engine)
    qtbot.addWidget(window)
    assert not window.isVisible()

    window.refresh_if_visible()

    assert engine.calls == 0


def test_discarded_notice_is_visible_when_they_exist(qtbot) -> None:
    class DiscardedEngine(FakeEngine):
        def discarded_permissions(self) -> tuple[str, ...]:
            return ("C:\\disco\\ido",)

    window = BoundaryWindow(DiscardedEngine())
    qtbot.addWidget(window)
    window.show()
    window.refresh()

    assert window.permissions_notice.isVisible()
    raw_value = window.permissions_notice.text()
    assert chr(0x200B) in raw_value
    text = _without_interruptions(raw_value)
    assert "C:\\disco\\ido" in text
    assert "no resuelven" in text


def test_discarded_notice_is_hidden_without_them(qtbot) -> None:
    window = _window(qtbot)
    assert not window.permissions_notice.isVisible()


def test_the_notice_has_an_accessible_name(qtbot) -> None:
    window = _window(qtbot)
    assert window.permissions_notice.accessibleName()


def test_the_mcp_notice_is_visible_when_present(qtbot) -> None:
    class NoticeEngine(FakeEngine):
        def mcp_notices(self) -> tuple[str, ...]:
            return ("El servidor MCP «busqueda» no arrancó: no se pudo arrancar busqueda: x",)

    window = BoundaryWindow(NoticeEngine())
    qtbot.addWidget(window)
    window.show()
    window.refresh()

    assert window.mcp_notice.isVisible()
    text = window.mcp_notice.text()
    assert "busqueda" in text
    assert "no arrancó" in text


def test_the_mcp_notice_combines_several_into_one_tag(qtbot) -> None:
    class TwoEngine(FakeEngine):
        def mcp_notices(self) -> tuple[str, ...]:
            return ("uno no arrancó", "dos declara una credencial en [mcp.env]")

    window = BoundaryWindow(TwoEngine())
    qtbot.addWidget(window)
    window.show()
    window.refresh()

    text = window.mcp_notice.text()
    assert "uno no arrancó" in text
    assert "dos declara una credencial" in text


def test_the_mcp_notice_is_hidden_without_notices(qtbot) -> None:
    window = _window(qtbot)
    assert not window.mcp_notice.isVisible()


def test_the_mcp_notice_has_accessible_name(qtbot) -> None:
    window = _window(qtbot)
    assert window.mcp_notice.accessibleName()


def test_the_mcp_notice_is_plain_text(qtbot) -> None:
    window = _window(qtbot)
    assert window.mcp_notice.textFormat() == Qt.TextFormat.PlainText


def _with_events(qtbot) -> BoundaryWindow:
    window = _window(qtbot)
    window.chips["eventos"].click()
    return window


def _column(window: BoundaryWindow, row: int, name: str) -> str:
    element = window.table.item(row, EVENTS_COLUMNS.index(name))
    assert element is not None
    return element.text()


def test_chip_events_is_present_and_is_exclusive(qtbot) -> None:
    assert "eventos" in CHIPS
    assert CHIPS[-1] == "eventos"
    window = _with_events(qtbot)
    assert window.chips["eventos"].isChecked()
    assert not window.chips["todo"].isChecked()
    assert not window.chips["acciones"].isChecked()


def test_chip_events_mutates_columns_and_renders_rows(qtbot) -> None:
    window = _with_events(qtbot)
    assert len(EVENTS_COLUMNS) == len(COLUMNS)
    assert EVENTS_COLUMNS == ["Cuándo", "Conversación", "Tipo", "Qué", "Estado", "Próximo"]
    headers = [window.table.horizontalHeaderItem(i).text() for i in range(window.table.columnCount())]
    assert headers == EVENTS_COLUMNS
    assert window.table.accessibleName() == EVENTS_TABLE_ACCESSIBLE_NAME
    assert window.table.rowCount() == len(EVENT_ROWS)

    assert _column(window, 0, "Conversación") == "Sobre el spike"
    assert _column(window, 0, "Tipo") == "⏰ recordatorio"
    assert _column(window, 0, "Qué") == "tomar el jarabe"
    assert _column(window, 0, "Estado") == "armado"
    assert "/" in _column(window, 0, "Próximo")
    assert "/" in _column(window, 0, "Cuándo")

    assert _column(window, 1, "Tipo") == "👁 carpeta"
    assert _column(window, 1, "Qué") == WATCHED_FOLDER
    assert _column(window, 1, "Próximo") == "—"
    assert _column(window, 2, "Tipo") == "🔌 USB"
    assert _column(window, 2, "Conversación") == "(borrada)"
    assert _column(window, 3, "Tipo") == "🔋 energía"
    assert _column(window, 3, "Estado") == "perdido"


def test_chip_events_teaches_the_folder_when_there_is_no_text(qtbot) -> None:
    window = _with_events(qtbot)
    assert _column(window, 1, "Qué") == WATCHED_FOLDER
    assert _column(window, 0, "Qué") == "tomar el jarabe", "el texto propio gana"


def test_chip_events_neutralizes_the_folder_of_the_what(qtbot) -> None:
    window = _window(qtbot)
    window._engine.given_event_rows[1]["descripcion"] = "C:\\Users\\maria\\Desca\u202egpj.exe"
    window.refresh()
    window.chips["eventos"].click()

    what = _column(window, 1, "Qué")
    assert "\u202e" not in what
    assert what.startswith("C:\\Users\\maria\\Desca")


def test_chip_events_neutralizes_the_what(qtbot) -> None:
    window = _with_events(qtbot)
    what = _column(window, 2, "Qué")
    assert "‮" not in what
    assert what == "pendrive"


def test_event_buttons_only_visible_under_chip(qtbot) -> None:
    window = _window(qtbot)
    window.show()
    assert window.cancel_event_button.isHidden()
    assert window.reactivate_event_button.isHidden()
    window.chips["eventos"].click()
    assert window.cancel_event_button.isVisible()
    assert window.reactivate_event_button.isVisible()
    window.chips["acciones"].click()
    assert window.cancel_event_button.isHidden()
    assert window.reactivate_event_button.isHidden()


def test_cancel_and_reactivate_enabled_by_row_state(qtbot) -> None:
    window = _with_events(qtbot)
    assert not window.cancel_event_button.isEnabled()
    assert not window.reactivate_event_button.isEnabled()

    window.table.selectRow(0)
    assert window.cancel_event_button.isEnabled()
    assert not window.reactivate_event_button.isEnabled()

    window.table.selectRow(1)
    assert window.cancel_event_button.isEnabled()
    assert window.reactivate_event_button.isEnabled()

    for row in (2, 3):
        window.table.selectRow(row)
        assert not window.cancel_event_button.isEnabled()
        assert not window.reactivate_event_button.isEnabled()


def test_cancel_act_on_chosen_row_and_refresh(qtbot) -> None:
    window = _with_events(qtbot)
    engine = window._engine
    assert isinstance(engine, FakeEngine)
    window.table.selectRow(0)

    window.cancel_event_button.click()

    assert engine.cancelled == [5]
    assert engine.reactivated == []
    assert _column(window, 0, "Estado") == "cancelado"
    assert not window.cancel_event_button.isEnabled()
    assert not window.reactivate_event_button.isEnabled()


def test_reactivate_act_on_silenced_and_refresh(qtbot) -> None:
    window = _with_events(qtbot)
    engine = window._engine
    assert isinstance(engine, FakeEngine)
    window.table.selectRow(1)

    window.reactivate_event_button.click()

    assert engine.reactivated == [4]
    assert engine.cancelled == []
    assert _column(window, 1, "Estado") == "armado"
    assert window.cancel_event_button.isEnabled()
    assert not window.reactivate_event_button.isEnabled()


def test_event_buttons_without_row_do_not_call_engine(qtbot) -> None:
    window = _with_events(qtbot)
    engine = window._engine
    assert isinstance(engine, FakeEngine)
    window.cancel_event_button.clicked.emit()
    window.reactivate_event_button.clicked.emit()
    assert engine.cancelled == []
    assert engine.reactivated == []


def test_engine_failure_on_cancel_notify_and_does_not_blow_up(qtbot, monkeypatch) -> None:
    window = _with_events(qtbot)
    engine = window._engine
    assert isinstance(engine, FakeEngine)
    engine.failure = TimeoutError("el motor no respondió en 5 s")
    notices: list[tuple[str, Exception]] = []
    monkeypatch.setattr(window, "_notify_failure", lambda what, error: notices.append((what, error)))
    window.table.selectRow(0)

    window.cancel_event_button.click()

    assert [what for what, _error in notices] == ["cancelar el evento"]
    assert isinstance(notices[0][1], TimeoutError)


def test_an_failure_to_refresh_after_acting_also_escapes_the_slot(qtbot, monkeypatch) -> None:
    window = _with_events(qtbot)
    engine = window._engine
    assert isinstance(engine, FakeEngine)
    notices: list[tuple[str, Exception]] = []
    monkeypatch.setattr(window, "_notify_failure", lambda what, error: notices.append((what, error)))
    window.table.selectRow(0)
    engine.listing_failure = TimeoutError("el motor no respondió en 5 s")

    window._on_event_cancel()

    assert engine.cancelled == [int(str(EVENT_ROWS[0]["id"]))], "la accion SI se hizo"
    assert [what for what, _error in notices] == ["cancelar el evento"]
    assert isinstance(notices[0][1], TimeoutError)


def test_error_event_box_uses_plain_text(qtbot) -> None:
    window = _with_events(qtbot)
    box = window._build_failure_box("cancelar el evento", RuntimeError("<b>x</b>"))
    assert box.textFormat() == Qt.TextFormat.PlainText
    assert "No se pudo cancelar el evento" in box.text()
    assert "<b>x</b>" in box.text()
    box.deleteLater()


def test_events_notice_is_visible_when_present(qtbot) -> None:
    window = BoundaryWindow(FakeEngine())
    qtbot.addWidget(window)
    engine = window._engine
    assert isinstance(engine, FakeEngine)
    engine.event_notices = (
        "Las vigilancias de carpeta están paradas: no hay una configuración utilizable",
        "El avisador tuvo un fallo: toast no mostrado: -2143420143",
    )
    window.show()
    window.refresh()
    assert window.events_notice.isVisible()
    text = window.events_notice.text()
    assert text.count("⚠") == 2
    assert "vigilancias de carpeta" in text
    assert "toast no mostrado" in text
    assert window.events_notice.textFormat() == Qt.TextFormat.PlainText
    assert window.events_notice.accessibleName() == "Aviso de recordatorios y vigilancias"


def test_events_notice_is_hidden_without_notices(qtbot) -> None:
    window = _window(qtbot)
    window.show()
    assert not window.events_notice.isVisible()


def test_the_voice_notice_is_visible_when_present(qtbot) -> None:
    window = BoundaryWindow(FakeEngine())
    qtbot.addWidget(window)
    engine = window._engine
    assert isinstance(engine, FakeEngine)
    engine.voice_only_notices = (
        "El motor de hablar no arrancó: no se pudo abrir la voz «es-ES-Elvira»",
        "El motor de oír no arrancó: instala proyecto_y[voz]",
    )
    window.show()
    window.refresh()
    assert window.voice_notice.isVisible()
    text = window.voice_notice.text()
    assert text.count("⚠") == 2
    assert "es-ES-Elvira" in text
    assert "proyecto_y[voz]" in text
    assert window.voice_notice.textFormat() == Qt.TextFormat.PlainText
    assert window.voice_notice.accessibleName() == "Aviso de voz"


def test_the_voice_notice_neutralizes_the_system_voice_name(qtbot) -> None:
    window = BoundaryWindow(FakeEngine())
    qtbot.addWidget(window)
    engine = window._engine
    assert isinstance(engine, FakeEngine)
    engine.voice_only_notices = (
        "Windows no tiene la voz 'es-ES-\u202eElvira'; las instaladas son: Micro\u200bsoft Helena",
    )
    window.show()
    window.refresh()

    text = window.voice_notice.text()
    assert "\u202e" not in text
    assert "\u200b" not in text
    assert "Microsoft Helena" in text


def test_the_voice_notice_hides_without_notices(qtbot) -> None:
    window = _window(qtbot)
    window.show()
    assert not window.voice_notice.isVisible()


def test_detail_of_an_event(qtbot) -> None:
    window = _with_events(qtbot)
    detail = window.detail_of(0)
    assert "Tipo: ⏰ recordatorio" in detail
    assert "Qué: tomar el jarabe" in detail
    assert "Estado: armado" in detail
    assert "Próximo:" in detail
    assert "Último disparo: —" in detail
    assert "Conversación: Sobre el spike" in detail
    usb_detail = window.detail_of(2)
    assert "Conversación: (borrada)" in usb_detail
    assert "‮" not in usb_detail


def test_choose_chip_is_public_and_renders_that_chip(qtbot) -> None:
    window = _window(qtbot)
    window.choose_chip("eventos")
    assert window.chips["eventos"].isChecked()
    assert window.table.accessibleName() == EVENTS_TABLE_ACCESSIBLE_NAME
    window.choose_chip("todo")
    assert window.chips["todo"].isChecked()
    assert window.table.accessibleName() == TABLE_ACCESSIBLE_NAME


def test_old_chips_remain_intact_after_events(qtbot) -> None:
    window = _with_events(qtbot)
    window.chips["todo"].click()
    headers = [window.table.horizontalHeaderItem(i).text() for i in range(window.table.columnCount())]
    assert headers == COLUMNS
    assert window.table.rowCount() == len(ROWS)
    assert window.table.accessibleName() == TABLE_ACCESSIBLE_NAME
