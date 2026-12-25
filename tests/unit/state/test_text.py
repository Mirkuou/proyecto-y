import pytest

from proyecto_y.state import Activity, Snapshot, line_text_of, tray_text

TABLE = [
    (Snapshot(Activity.IS_LISTENING), "\U0001f3a4 Escuchando"),
    (Snapshot(Activity.TRANSCRIBING), "\u270d Transcribiendo…"),
    (Snapshot(Activity.THINKING), "\U0001f4ad Pensando…"),
    (Snapshot(Activity.CONSULTING, "anthropic"), "\u21d7 Consultando a anthropic…"),
    (Snapshot(Activity.RESPONDING), "\u270e Respondiendo…"),
    (Snapshot(Activity.SPEAKING), "\U0001f50a Hablando"),
    (
        Snapshot(Activity.AWAITING_CONFIRMATION),
        "\u23f3 Esperando tu confirmación",
    ),
    (Snapshot(Activity.ERROR, "No se pudo responder"), "\u26a0 No se pudo responder"),
    (Snapshot(Activity.ERROR, "Falló la voz"), "\u26a0 Falló la voz"),
    (Snapshot(Activity.IDLE), ""),
]


@pytest.mark.parametrize(("inst", "line"), TABLE, ids=[f"{i.activity}" for i, _l in TABLE])
def test_the_line_of_each_activity(inst: Snapshot, line: str) -> None:
    assert line_text_of(inst) == line


def test_the_table_covers_the_nine_activities() -> None:
    assert {inst.activity for inst, _line in TABLE} == set(Activity)


def test_at_rest_the_line_is_empty() -> None:
    assert line_text_of(Snapshot(Activity.IDLE)) == ""


def test_the_destination_comes_out_as_plain_text() -> None:
    destination = "<b>srv</b> *x* &amp;"
    inst = Snapshot(Activity.CONSULTING, destination)
    assert line_text_of(inst) == f"\u21d7 Consultando a {destination}…"


def test_a_destination_with_keys_is_not_interpreted() -> None:
    inst = Snapshot(Activity.CONSULTING, "{0}{detail}")
    assert line_text_of(inst) == "\u21d7 Consultando a {0}{detail}…"


def test_the_idle_tray_is_only_the_name() -> None:
    assert tray_text(Snapshot(Activity.IDLE), "Proyecto Y") == "Proyecto Y"


def test_the_talking_tray() -> None:
    inst = Snapshot(Activity.SPEAKING)
    assert tray_text(inst, "Proyecto Y") == "Proyecto Y — \U0001f50a Hablando"


@pytest.mark.parametrize(
    ("inst", "line"),
    [row for row in TABLE if row[0].activity is not Activity.IDLE],
    ids=[f"{i.activity}" for i, _l in TABLE if i.activity is not Activity.IDLE],
)
def test_the_tray_out_of_rest_is_the_name_with_the_line(inst: Snapshot, line: str) -> None:
    assert tray_text(inst, "Otro") == f"Otro — {line}"
