import ast
import json
import re
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from proyecto_y.app import render
from proyecto_y.domain.documents import READ_OPERATION, SEARCH_OPERATION
from proyecto_y.domain.errors import AuthFailed
from proyecto_y.domain.memory import ASSISTANT_ORIGIN, USER_ORIGIN
from proyecto_y.domain.messages import (
    ContentPart,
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
from proyecto_y.domain.streaming import ConsultationDone, FiredEvent, VoiceDone
from proyecto_y.voice.wiring import spoken_excerpt


def _message(**changes: object) -> Message:
    base: dict[str, object] = {
        "role": Role.ASSISTANT,
        "content": (TextPart("hola"),),
        "created_at": datetime(2026, 8, 28, 14, 32, tzinfo=UTC),
        "status": MessageStatus.COMPLETE,
        "provider": "local",
    }
    base.update(changes)
    return Message(**base)  # type: ignore[arg-type]


def test_header_names_provider() -> None:
    assert "local" in render.header(_message()).detail


def test_no_provider_header_invents_none() -> None:
    header = render.header(_message(provider=None))
    assert header.who == "Asistente"
    assert "None" not in header.detail


def test_an_empty_provider_is_treated_as_absent() -> None:
    header = render.header(_message(provider="   "))
    assert header.detail.count(" · ") == 0


def test_provider_identifier_is_literal() -> None:
    provider = "\"><b>malo</b> ' fin"
    header = render.header(_message(provider=provider))
    assert header.detail.startswith(provider + " · ")


def test_the_hour_is_taught_in_local_zone() -> None:
    utc = datetime(2026, 8, 28, 22, 30, tzinfo=UTC)
    expected = utc.astimezone().strftime("%H:%M")
    assert expected in render.header(_message(created_at=utc)).detail


def test_header_shows_time_only_if_message_today() -> None:
    now = datetime(2026, 8, 28, 20, 15, tzinfo=UTC)
    detail = render.header(_message(created_at=now), now=now).detail
    assert detail.rsplit(" · ", 1)[-1] == now.astimezone().strftime("%H:%M")


def test_header_shows_date_if_message_not_today() -> None:
    now = datetime(2026, 8, 28, 20, 15, tzinfo=UTC)
    created = now - timedelta(days=21)
    detail = render.header(_message(created_at=created), now=now).detail
    assert detail.endswith(created.astimezone().strftime("%d/%m/%y %H:%M"))


def test_a_truncated_response_says_it() -> None:
    body = render.body_markdown(_message(status=MessageStatus.TRUNCADO))
    assert body.startswith("hola")
    assert render.TRUNCATED_MARK in body


def test_a_truncated_response_closes_the_open_code_fence() -> None:
    content = (TextPart("texto\n\n```python\ndef f():\n    pass"),)
    message = _message(content=content, status=MessageStatus.TRUNCADO)
    body = render.body_markdown(message)
    expected = "texto\n\n```python\ndef f():\n    pass\n```" + f"\n\n{render.TRUNCATED_MARK}"
    assert body == expected


def test_an_indented_fence_inside_a_list_also_closes() -> None:
    content = (TextPart("- paso 1\n  ```python\n  def f():\n      pass"),)
    message = _message(content=content, status=MessageStatus.TRUNCADO)
    body = render.body_markdown(message)
    assert body.count("```") == 2


def test_complete_response_has_no_marking() -> None:
    assert render.body_markdown(_message()) == "hola"


def test_failed_message_carries_its_own_mark() -> None:
    body = render.body_markdown(_message(status=MessageStatus.FAILED_ITEM))
    assert body.startswith("hola")
    assert render.FAILED_MARK in body


def test_a_failed_and_a_complete_with_the_same_text_are_not_equal() -> None:
    complete = render.body_markdown(_message(status=MessageStatus.COMPLETE))
    failed_item = render.body_markdown(_message(status=MessageStatus.FAILED_ITEM))
    assert complete != failed_item


def test_an_empty_truncated_response_does_not_leave_blank_lines() -> None:
    assert render.with_state_mark("", MessageStatus.TRUNCADO) == render.TRUNCATED_MARK


def test_a_failed_empty_item_does_not_leave_blank_lines() -> None:
    assert render.with_state_mark("", MessageStatus.FAILED_ITEM) == render.FAILED_MARK


def test_live_error_teaches_suggested_action_too() -> None:
    error = AuthFailed("anthropic")
    body = render.error_body_markdown(error)
    assert error.user_message() in body
    assert error.suggested_action() in body


def test_emphasis_marks_are_italic_not_underlined() -> None:
    assert not render.TRUNCATED_MARK.startswith("_")
    assert render.TRUNCATED_MARK.startswith("*") and render.TRUNCATED_MARK.endswith("*")
    action = AuthFailed("anthropic").suggested_action()
    body = render.error_body_markdown(AuthFailed("anthropic"))
    assert f"*{action}*" in body
    assert f"_{action}_" not in body


def test_role_name_covers_all_roles() -> None:
    assert set(render.ROLE_NAMES) == set(Role)


def test_title_exits_first_message() -> None:
    assert render.title_from("  ¿cuánto   gasté\n este mes? ") == "¿cuánto gasté este mes?"


def test_a_long_title_is_trimmed_with_ellipsis_points() -> None:
    title = render.title_from("x" * 200)
    assert len(title) <= render.TITLE_LIMIT
    assert title.endswith("…")


def test_an_empty_message_keeps_the_provisional_title() -> None:
    assert render.title_from("   \n  ") == render.PROVISIONAL_TITLE


def _line(**changes: object) -> str:
    base: dict[str, object] = {
        "destination": "anthropic",
        "input_tokens": 1000,
        "output_tokens": 234,
        "usd_cost": 0.0021,
        "denied": False,
        "left": True,
        "reason": "",
    }
    base.update(changes)
    return render.consultation_line(**base)  # type: ignore[arg-type]


def _parts(question: str = "¿cuánto gasté?", **changes: object) -> tuple[ContentPart, ...]:
    data: dict[str, object] = {
        "destino": "anthropic",
        "respuesta": "42 euros",
        "tokens_entrada": 1000,
        "tokens_salida": 234,
        "coste_usd": 0.0021,
        "denegada": False,
        "salio": True,
        "motivo": "",
    }
    data.update(changes)
    return (
        ToolUsePart(id="consulta-1", name="consultar", input={"pregunta": question}),
        ToolResultPart(tool_use_id="consulta-1", content=json.dumps(data, ensure_ascii=False)),
    )


def _message_with_consultation(**changes: object) -> Message:
    return _message(content=(*_parts(), TextPart("respuesta final")), **changes)


def test_digits_below_a_thousand_remain_as_is() -> None:
    assert render.format_figure(0) == "0"
    assert render.format_figure(999) == "999"


def test_from_thousand_to_ten_thousand_digits_have_one_decimal() -> None:
    assert render.format_figure(1000) == "1,0k"
    assert render.format_figure(1234) == "1,2k"
    assert render.format_figure(9999) == "10,0k"


def test_digits_rounded_from_ten_thousand() -> None:
    assert render.format_figure(10000) == "10k"
    assert render.format_figure(22400) == "22k"


def test_decimal_digits_use_comma() -> None:
    assert "." not in render.format_figure(1234)


def test_line_leads_with_egress() -> None:
    assert _line() == "⇗ Salió del equipo → anthropic · 1,2k tokens · 0,0021 $"


def test_line_sums_tokens_go_and_return() -> None:
    assert "1,0k tokens" in _line(input_tokens=500, output_tokens=500)


def test_no_cost_the_line_does_not_invent_one() -> None:
    line = _line(usd_cost=None)
    assert "$" not in line
    assert "tokens" in line


def test_the_spending_of_the_session_goes_to_the_side_of_the_punctual() -> None:
    assert _line(session_spending=0.014).endswith("· sesión 0,014 $")


def test_a_reason_in_a_successful_consultation_exits_as_note() -> None:
    note = "el redactor no respondió: se envió la pregunta tal cual"
    assert _line(reason=note).endswith(f"· nota: {note}")


def test_denied_consultation_states_it_and_does_not_show_tokens_or_cost() -> None:
    line = _line(denied=True, left=False, reason="lleva un DNI", session_spending=0.014)
    assert line == "Frontera: no se envió → anthropic · lleva un DNI"


def test_a_denial_without_destination_does_not_leave_the_gap() -> None:
    line = _line(destination="", denied=True, left=False, reason="no hay consultor disponible")
    assert line == "Frontera: no se envió → — · no hay consultor disponible"


def test_a_denial_that_did_come_out_teaches_what_it_cost() -> None:
    line = _line(denied=True, left=True, reason="el consultor no devolvió ninguna respuesta")
    assert line == (
        "⇗ Salió del equipo → anthropic · 1,2k tokens · 0,0021 $ · "
        "sin respuesta útil: el consultor no devolvió ninguna respuesta"
    )
    assert "· sesión 0,014 $ ·" in _line(denied=True, left=True, reason="sin nada", session_spending=0.014)


def test_the_reason_a_consultation_is_neutralized_as_markdown() -> None:
    poison = "[pincha](http://evil)"
    escaped = r"\[pincha\]\(http://evil\)"
    assert _line(denied=True, left=False, reason=poison, neutralize=True) == (
        f"Frontera: no se envió → anthropic · {escaped}"
    )
    assert _line(denied=True, left=True, reason=poison, neutralize=True).endswith(f"· sin respuesta útil: {escaped}")
    assert _line(reason=poison, neutralize=True).endswith(f"· nota: {escaped}")


def test_without_flag_the_reason_goes_raw() -> None:
    poison = "[pincha](http://evil)"
    assert _line(denied=True, left=False, reason=poison).endswith(f"· {poison}")
    assert _line(denied=True, left=True, reason=poison).endswith(f"· sin respuesta útil: {poison}")
    assert _line(reason=poison).endswith(f"· nota: {poison}")
    assert "\\" not in _line(reason=poison)


def test_persisted_block_also_neutralizes_reason() -> None:
    parts = _parts(denegada=True, motivo="[pincha](http://evil)")
    block = render.consultation_block_markdown(parts, expanded=False, message_index=0)
    assert r"\[pincha\]\(http://evil\)" in block
    assert "[pincha](http://evil)" not in block


def test_line_can_be_rendered_directly_from_event() -> None:
    done_item = ConsultationDone(
        destination="anthropic",
        question="¿cuánto gasté?",
        response="42 euros",
        input_tokens=1000,
        output_tokens=234,
        usd_cost=0.0021,
        left=True,
    )
    assert render.line_from_done(done_item, 0.014) == _line(session_spending=0.014)


def test_event_line_does_not_hide_a_spending_event_that_occurred() -> None:
    done_item = ConsultationDone(
        destination="anthropic",
        question="¿cuánto gasté?",
        response="",
        input_tokens=1000,
        output_tokens=234,
        usd_cost=0.0021,
        denied=True,
        left=True,
        reason="el consultor no devolvió ninguna respuesta",
    )
    assert render.line_from_done(done_item) == _line(denied=True, left=True, reason=done_item.reason)
    assert "0,0021 $" in render.line_from_done(done_item)


def test_collapsed_block_is_line_and_anchor() -> None:
    assert render.consultation_block_markdown(_parts(), False, 3) == (
        "⇗ Salió del equipo → anthropic · 1,2k tokens · 0,0021 $  [ver detalle](toggle:3)"
    )


def test_the_collapsed_block_does_not_show_the_question() -> None:
    block = render.consultation_block_markdown(_parts(), False, 3)
    assert "¿cuánto gasté?" not in block
    assert "42 euros" not in block


def test_expanded_block_shows_literal_question_and_answer() -> None:
    block = render.consultation_block_markdown(_parts(), True, 3)
    assert block.startswith("⇗ Salió del equipo → anthropic")
    assert "[ocultar](toggle:3)" in block
    assert "> → ¿cuánto gasté?" in block
    assert "> ← 42 euros" in block


def test_anchor_points_to_passed_message() -> None:
    assert "(toggle:7)" in render.consultation_block_markdown(_parts(), False, 7)


def test_every_citation_line_carries_its_marking() -> None:
    block = render.consultation_block_markdown(_parts(respuesta="uno\n\ndos"), True, 0)
    citation = block.split("\n\n", 1)[1]
    assert all(line.startswith(">") for line in citation.splitlines())
    assert "> dos" in citation


def test_long_response_trimmed_in_half() -> None:
    response = "\n".join(f"linea {i:02d}" for i in range(40))
    block = render.consultation_block_markdown(_parts(respuesta=response), True, 0)
    assert "linea 00" in block and "linea 09" in block
    assert "linea 30" in block and "linea 39" in block
    assert "linea 20" not in block
    assert "20 líneas" in block


def test_response_exactly_at_limit_goes_whole() -> None:
    response = "\n".join(f"linea {i:02d}" for i in range(24))
    block = render.consultation_block_markdown(_parts(respuesta=response), True, 0)
    assert "linea 12" in block
    assert "líneas" not in block


def test_degrade_line_in_broken_json_instead_of_blowing_up() -> None:
    parts = (
        ToolUsePart(id="consulta-1", name="consultar", input={"pregunta": "¿?"}),
        ToolResultPart(tool_use_id="consulta-1", content="{esto no es json"),
    )
    block = render.consultation_block_markdown(parts, False, 0)
    assert block.startswith("⇗ Salió del equipo → —")
    assert "— tokens" in block
    assert "$" not in block


def test_missing_keys_degrade_the_line() -> None:
    parts = (
        ToolUsePart(id="consulta-1", name="consultar", input={"pregunta": "¿?"}),
        ToolResultPart(tool_use_id="consulta-1", content="{}"),
    )
    block = render.consultation_block_markdown(parts, False, 0)
    assert block.startswith("⇗ Salió del equipo → —")
    assert "— tokens" in block


def test_block_reads_json_if_egress_occurred() -> None:
    parts = _parts(
        denegada=True,
        salio=True,
        respuesta="",
        motivo="el consultor no devolvió ninguna respuesta",
    )
    block = render.consultation_block_markdown(parts, False, 0)
    assert block.startswith("⇗ Salió del equipo → anthropic · 1,2k tokens · 0,0021 $")
    assert "sin respuesta útil" in block


def test_no_invent_egress_when_key_missing_and_exited() -> None:
    data: dict[str, object] = {
        "destino": "anthropic",
        "respuesta": "",
        "denegada": True,
        "motivo": "lleva un DNI",
    }
    for value in ({}, {"salio": "sí"}):
        parts = (
            ToolUsePart(id="consulta-1", name="consultar", input={"pregunta": "¿?"}),
            ToolResultPart(
                tool_use_id="consulta-1",
                content=json.dumps({**data, **value}, ensure_ascii=False),
            ),
        )
        block = render.consultation_block_markdown(parts, False, 0)
        assert block.startswith("Frontera: no se envió → anthropic · lleva un DNI")


def test_a_denied_lie_does_not_hide_egress() -> None:
    block = render.consultation_block_markdown(_parts(denegada="no"), False, 0)
    assert block.startswith("⇗ Salió del equipo")


def test_without_consultation_parts_no_block() -> None:
    assert render.consultation_block_markdown((TextPart("hola"),), False, 0) == ""


def test_non_consultation_tools_do_not_paint_block() -> None:
    parts = (
        ToolUsePart(id="x1", name="leer_fichero", input={"ruta": "c:/notas.txt"}),
        ToolResultPart(tool_use_id="x1", content="contenido"),
    )
    assert render.consultation_block_markdown(parts, False, 0) == ""


def test_no_use_result_does_not_render_block() -> None:
    parts = (ToolUsePart(id="consulta-1", name="consultar", input={"pregunta": "¿?"}),)
    assert render.consultation_block_markdown(parts, False, 0) == ""


def test_without_readable_question_detail_does_not_lie() -> None:
    unreadable = ToolUsePart(id="consulta-1", name="consultar", input={"crudo": "{{"})
    parts = (unreadable, *_parts()[1:])
    assert "> → —" in render.consultation_block_markdown(parts, True, 0)


def test_the_pair_is_matched_by_id_and_not_by_position() -> None:
    consult_usage, consultation_result = _parts()
    parts = (
        consult_usage,
        ToolResultPart(tool_use_id="fichero-1", content="contenido local"),
        ToolUsePart(id="fichero-1", name="leer_fichero", input={"ruta": "c:/notas.txt"}),
        consultation_result,
    )
    block = render.consultation_block_markdown(parts, True, 0)
    assert block.startswith("⇗ Salió del equipo → anthropic · 1,2k tokens · 0,0021 $")
    assert "> ← 42 euros" in block
    assert "contenido local" not in block


def test_a_boolean_among_tokens_does_not_render_like_a_token() -> None:
    block = render.consultation_block_markdown(_parts(tokens_entrada=True), False, 0)
    assert "— tokens" in block
    assert "1 tokens" not in block


def test_a_minuscule_cost_does_not_render_as_zero() -> None:
    assert _line(usd_cost=0.00004).endswith("· 0,0001 $")


def test_a_zero_cost_of_truth_if_it_is_zero() -> None:
    assert _line(usd_cost=0.0).endswith("· 0,00 $")


def test_a_cost_that_is_not_a_number_degrades_instead_of_rendering_nan() -> None:
    assert _line(usd_cost=float("nan")).endswith("· — $")
    assert _line(usd_cost=float("inf")).endswith("· — $")


def test_body_precedes_block_over_text() -> None:
    body = render.body_markdown(_message_with_consultation())
    assert body.startswith("⇗ Salió del equipo")
    assert body.index("Salió del equipo") < body.index("respuesta final")


def test_body_of_a_message_without_consultation_does_not_change() -> None:
    message = _message(status=MessageStatus.TRUNCADO)
    assert render.body_markdown(message) == render.with_state_mark(message.plain_text(), message.status)


def test_the_expanded_body_carries_the_question() -> None:
    body = render.body_markdown(_message_with_consultation(), expanded_consultation=True, message_index=2)
    assert "> → ¿cuánto gasté?" in body
    assert "[ocultar](toggle:2)" in body


def test_the_block_coexists_with_the_state_marking() -> None:
    body = render.body_markdown(_message_with_consultation(status=MessageStatus.TRUNCADO))
    assert body.startswith("⇗ Salió del equipo")
    assert body.endswith(render.TRUNCATED_MARK)


def test_a_query_without_final_text_does_not_leave_blank_lines() -> None:
    message = _message(content=_parts())
    assert render.body_markdown(message) == render.consultation_block_markdown(message.content, False, -1)


def test_the_json_keys_are_those_written_by_the_agent() -> None:
    from proyecto_y.orchestration.agent import CONSULT_NAME, _consultation_json

    assert render.CONSULT_NAME == CONSULT_NAME
    done_item = ConsultationDone(
        destination="anthropic",
        question="¿cuánto gasté?",
        response="42 euros",
        input_tokens=1000,
        output_tokens=234,
        usd_cost=0.0021,
    )
    parts = (
        ToolUsePart(id="consulta-1", name=CONSULT_NAME, input={"pregunta": done_item.question}),
        ToolResultPart(tool_use_id="consulta-1", content=_consultation_json(done_item)),
    )
    block = render.consultation_block_markdown(parts, True, 0)
    assert block.startswith(render.line_from_done(done_item))
    assert "> ← 42 euros" in block


def _voice(**changes: object) -> VoiceDone:
    base: dict[str, object] = {
        "destination": "openai",
        "action": "transcribir",
        "seconds": 4.2,
        "characters": 0,
        "usd_cost": 0.0002,
        "denied": False,
        "reason": "",
    }
    base.update(changes)
    return VoiceDone(**base)  # type: ignore[arg-type]


def test_transcribed_voice_line_leads_like_consultation_line() -> None:
    assert render.voice_line(_voice()) == "🎤 ⇗ Salió del equipo → openai · 4,2 s · 0,0002 $"


def test_spoken_voice_line_shows_characters_and_free_of_charge() -> None:
    done_item = _voice(action="hablar", characters=812, usd_cost=None)
    assert render.voice_line(done_item) == "🔊 ⇗ Salió del equipo → openai · 812 caracteres · sin tarifa"


def test_a_denied_voice_does_not_repeat_the_tag_as_reason() -> None:
    done_item = _voice(
        action="hablar",
        characters=812,
        usd_cost=None,
        denied=True,
        reason=render.DENIED_LABEL,
    )
    assert render.voice_line(done_item) == "🔊 Frontera: no se envió → openai"


def test_a_denied_voice_with_own_reason_teaches_it() -> None:
    done_item = _voice(action="hablar", characters=812, usd_cost=None, denied=True, reason="por reglas")
    assert render.voice_line(done_item) == "🔊 Frontera: no se envió → openai · por reglas"


def test_a_denied_voice_does_not_show_measure_or_cost_or_session() -> None:
    done_item = _voice(denied=True, reason="por reglas")
    line = render.voice_line(done_item, session_spending=0.014)
    assert "s ·" not in line
    assert "$" not in line
    assert "sesión" not in line


def test_a_voice_with_note_returns_like_a_consultation_with_note() -> None:
    note = "la clave de openai no es válida o falta"
    done_item = _voice(usd_cost=None, reason=note)
    assert render.voice_line(done_item) == ("🎤 ⇗ Salió del equipo → openai · 4,2 s · sin tarifa · nota: " + note)


def test_spoken_voice_line_shows_session_spending() -> None:
    line = render.voice_line(_voice(), session_spending=0.014)
    assert line == "🎤 ⇗ Salió del equipo → openai · 4,2 s · 0,0002 $ · sesión 0,014 $"


def test_an_unknown_voice_action_blows_up() -> None:
    with pytest.raises(ValueError):
        render.voice_line(_voice(action="cantar"))


def test_voice_seconds_use_decimal_comma() -> None:
    assert "12,0 s" in render.voice_line(_voice(seconds=12.0))


def test_voice_cost_reuses_the_formatting_cost_of_consultation() -> None:
    assert "0,0001 $" in render.voice_line(_voice(usd_cost=0.00001))
    assert "0,00 $" in render.voice_line(_voice(usd_cost=0.0))


def test_a_denied_voice_neutralizes_the_reason_as_markdown() -> None:
    done_item = _voice(denied=True, reason="[pincha](http://evil)")
    assert render.voice_line(done_item) == "🎤 Frontera: no se envió → openai · \\[pincha\\]\\(http://evil\\)"


def test_a_voice_with_note_neutralizes_the_reason_as_markdown() -> None:
    done_item = _voice(reason="[pincha](http://evil)")
    assert render.voice_line(done_item) == (
        "🎤 ⇗ Salió del equipo → openai · 4,2 s · 0,0002 $ · nota: \\[pincha\\]\\(http://evil\\)"
    )


def test_a_voice_without_a_target_does_not_leave_the_gap_when_exiting() -> None:
    assert render.voice_line(_voice(destination="")) == "🎤 ⇗ Salió del equipo → — · 4,2 s · 0,0002 $"


def test_a_voice_without_target_does_not_leave_the_gap_when_denying() -> None:
    done_item = _voice(destination="", denied=True, reason="por reglas")
    assert render.voice_line(done_item) == "🎤 Frontera: no se envió → — · por reglas"


def test_spending_and_chat_line_measure_the_same_when_speaking() -> None:
    for characters in (812, 7):
        line = render.voice_line(_voice(action="hablar", characters=characters, usd_cost=None))
        excerpt = spoken_excerpt(characters)
        measure = excerpt.removeprefix("🔊 ")
        assert measure != excerpt
        assert f"{render.SEPARATOR}{measure}{render.SEPARATOR}" in line

    assert spoken_excerpt(812) == "🔊 812 caracteres"
    assert render.voice_line(_voice(action="hablar", characters=812, usd_cost=None)) == (
        "🔊 ⇗ Salió del equipo → openai · 812 caracteres · sin tarifa"
    )


def _file_parts(
    name: str = "leer_fichero",
    id_: str = "f1",
    path: str = "c:/notas.txt",
    detail: str = "12 bytes",
    text: str | None = None,
    reason: str = "",
) -> tuple[ContentPart, ...]:
    if text is None:
        text = f"ruta: {path}\ntamaño: {detail}\ncodificación: utf-8\nrecortado: no\n---\nhola"
    data = {"ruta": path, "detalle": detail, "texto": text, "motivo": reason}
    return (
        ToolUsePart(id=id_, name=name, input={"ruta": path}),
        ToolResultPart(tool_use_id=id_, content=json.dumps(data, ensure_ascii=False)),
    )


def test_a_read_folds_into_icon_path_and_detail() -> None:
    block = render.files_block_markdown(_file_parts(), False, 3)
    assert block == "📄 Leyó c:/notas\\.txt · 12 bytes  [ver detalle](toggle:3)"


def test_the_terminal_line_and_the_collapse_count_the_same() -> None:
    block = render.files_block_markdown(_file_parts(path="c:/notas", detail="12 bytes", reason=""), False, 0)
    collapsed = block.removesuffix("  [ver detalle](toggle:0)")
    assert collapsed != block
    assert render.action_line("leer_fichero", "c:/notas", "12 bytes", "") == collapsed

    denied_block = render.files_block_markdown(_file_parts(path="c:/notas", detail="", reason="denegado"), False, 0)
    collapsed_denied = denied_block.removesuffix("  [ver detalle](toggle:0)")
    denied_terminal = render.action_line("leer_fichero", "c:/notas", "", "denegado")
    assert denied_terminal == collapsed_denied
    assert collapsed_denied.startswith("🚫 No leyó")

    block_link = render.files_block_markdown(_file_parts(path="[x](y)", detail="1 bytes", reason=""), False, 0)
    collapsed_link = block_link.removesuffix("  [ver detalle](toggle:0)")
    terminal_link = render.action_line("leer_fichero", "[x](y)", "1 bytes", "")
    assert "\\[x\\]\\(y\\)" in collapsed_link
    assert "[x](y)" not in collapsed_link
    assert "[x](y)" in terminal_link


def test_a_listing_folds_into_icon_path_and_entries() -> None:
    parts = _file_parts(
        name="listar_carpeta",
        path="c:/proyecto",
        detail="5 entradas",
        text="carpeta: c:/proyecto\nentradas: 5\n---\na.txt\nb.txt",
    )
    block = render.files_block_markdown(parts, False, 3)
    assert block == "📁 Listó c:/proyecto · 5 entradas  [ver detalle](toggle:3)"


def test_a_denied_read_folds_into_reason_and_not_into_content() -> None:
    parts = _file_parts(
        path="c:/secreto.txt",
        detail="",
        text="no se leyó «c:/secreto.txt»: fuera de lo permitido",
        reason="fuera de lo permitido",
    )
    block = render.files_block_markdown(parts, False, 3)
    assert block == "🚫 No leyó c:/secreto\\.txt · fuera de lo permitido  [ver detalle](toggle:3)"
    assert "⇗" not in block
    assert "$" not in block


def test_a_denied_listing_says_not_ready() -> None:
    parts = _file_parts(
        name="listar_carpeta",
        path="c:/fuera",
        detail="",
        text="no se listó «c:/fuera»: fuera de lo permitido",
        reason="fuera de lo permitido",
    )
    block = render.files_block_markdown(parts, False, 3)
    assert block.startswith("🚫 No listó c:/fuera · fuera de lo permitido")


def test_a_granted_read_that_failed_on_disk_folds_into_denied() -> None:
    parts = _file_parts(
        path="c:/una_carpeta",
        detail="",
        text="no se pudo leer «c:/una_carpeta»: Acceso denegado",
        reason="Acceso denegado",
    )
    block = render.files_block_markdown(parts, False, 3)
    assert block.startswith("🚫 No leyó c:/una\\_carpeta · Acceso denegado")
    assert "📄" not in block


def test_file_block_does_not_show_egress_or_cost() -> None:
    block = render.files_block_markdown(_file_parts(), True, 0)
    assert render.EGRESS_LABEL not in block
    assert "$" not in block


def test_the_expanded_file_block_cites_what_the_model_saw() -> None:
    block = render.files_block_markdown(_file_parts(), True, 3)
    assert "[ocultar](toggle:3)" in block
    assert "> ruta: c:/notas.txt" in block
    assert "> hola" in block


def test_an_expanded_denial_only_repeats_the_denial_sentence() -> None:
    parts = _file_parts(
        path="c:/secreto.txt",
        detail="",
        text="no se leyó «c:/secreto.txt»: fuera de lo permitido",
        reason="fuera de lo permitido",
    )
    block = render.files_block_markdown(parts, True, 3)
    citation = block.split("\n\n", 1)[1]
    assert citation == "> no se leyó «c:/secreto.txt»: fuera de lo permitido"


def test_a_path_with_link_syntax_is_not_rendered_as_a_live_link() -> None:
    parts = _file_parts(
        path="[pincha](http://evil.example)",
        detail="",
        text="no se leyó «[pincha](http://evil.example)»: fuera de lo permitido",
        reason="fuera de lo permitido",
    )
    block = render.files_block_markdown(parts, False, 3)
    assert "[pincha](http://evil.example)" not in block
    assert "\\[pincha\\]\\(http://evil\\.example\\)" in block
    assert "evil.example" not in block


def test_a_reason_with_link_syntax_also_does_not_render_live() -> None:
    parts = _file_parts(
        path="c:/secreto.txt",
        detail="",
        text="no se leyó «c:/secreto.txt»: motivo",
        reason="[pincha](http://evil.example)",
    )
    block = render.files_block_markdown(parts, False, 3)
    assert "[pincha](http://evil.example)" not in block


def test_without_file_parts_no_block() -> None:
    assert render.files_block_markdown((TextPart("hola"),), False, 0) == ""


def test_consultation_parts_do_not_activate_the_file_block() -> None:
    assert render.files_block_markdown(_parts(), False, 0) == ""


def test_file_parts_do_not_activate_the_consultation_block() -> None:
    assert render.consultation_block_markdown(_file_parts(), False, 0) == ""


def test_two_calls_in_same_turn_paint_two_lines() -> None:
    read_item = _file_parts(id_="f1", path="c:/a.txt")
    listed = _file_parts(name="listar_carpeta", id_="f2", path="c:/b", detail="1 entradas")
    block = render.files_block_markdown((*read_item, *listed), False, 0)
    assert "📄 Leyó c:/a\\.txt" in block
    assert "📁 Listó c:/b" in block


def test_degrade_files_in_broken_json_without_blowing_up() -> None:
    parts = (
        ToolUsePart(id="f1", name="leer_fichero", input={"ruta": "c:/notas.txt"}),
        ToolResultPart(tool_use_id="f1", content="{esto no es json"),
    )
    block = render.files_block_markdown(parts, False, 0)
    assert block.startswith("📄 Leyó")
    assert render.SCRIPT in block


def test_no_file_use_result_does_not_render_block() -> None:
    parts = (ToolUsePart(id="f1", name="leer_fichero", input={"ruta": "c:/notas.txt"}),)
    assert render.files_block_markdown(parts, False, 0) == ""


def test_body_precedes_file_block_over_text() -> None:
    message = _message(content=(*_file_parts(), TextPart("lei el fichero")))
    body = render.body_markdown(message)
    assert body.startswith("📄 Leyó")
    assert body.index("Leyó") < body.index("lei el fichero")


def test_the_body_renders_consultation_and_file_at_once() -> None:
    message = _message(content=(*_parts(), *_file_parts(id_="f1")))
    body = render.body_markdown(message)
    assert "⇗ Salió del equipo" in body
    assert "📄 Leyó c:/notas\\.txt" in body


def test_action_json_keys_are_those_written_by_the_agent() -> None:
    from proyecto_y.orchestration.agent import _action_json
    from proyecto_y.tools.files import LIST_NAME, READ_NAME, DoneAction

    assert render.FILES_NAMES == (READ_NAME, LIST_NAME)
    done_item = DoneAction(path="c:/notas.txt", detail="12 bytes", reason="")
    parts = (
        ToolUsePart(id="f1", name=READ_NAME, input={"ruta": "c:/notas.txt"}),
        ToolResultPart(tool_use_id="f1", content=_action_json(done_item, "ruta: c:/notas.txt\n---\nhola")),
    )
    block = render.files_block_markdown(parts, True, 0)
    assert block.startswith("📄 Leyó c:/notas\\.txt · 12 bytes")
    assert "> ruta: c:/notas.txt" in block


def _modules_imported_by(file: Path) -> set[str]:
    tree = ast.parse(file.read_text(encoding="utf-8"), filename=str(file))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)
    return modules


def test_render_no_matter_qt() -> None:
    file = Path(render.__file__)  # type: ignore[arg-type]
    modules = _modules_imported_by(file)
    forbidden = ("PySide6", "shiboken", "shiboken6")
    violations = [m for m in modules if m.startswith(forbidden)]
    assert not violations, f"render.py importa Qt: {violations}"


ECHO_REMINDER = "jueves 3 de septiembre, 09:00 (UTC-5), una vez"
ECHO_ESCAPED = "jueves 3 de septiembre, 09:00 \\(UTC\\-5\\), una vez"


def _event_parts(
    name: str = "programar_recordatorio",
    id_: str = "e1",
    description: str = ECHO_REMINDER,
    detail: str = "la medicación",
    text: str | None = None,
    reason: str = "",
) -> tuple[ContentPart, ...]:
    if text is None:
        text = f"Programado (#1): {description} — «{detail}»"
    data = {
        "descripcion": description,
        "detalle": detail,
        "texto": text,
        "motivo": reason,
    }
    return (
        ToolUsePart(id=id_, name=name, input={"texto": detail}),
        ToolResultPart(tool_use_id=id_, content=json.dumps(data, ensure_ascii=False)),
    )


def test_reminder_folds_into_eco_icon_and_text() -> None:
    block = render.events_block_markdown(_event_parts(), False, 3)
    assert block == f"⏰ Programó {ECHO_ESCAPED} · la medicación  [ver detalle](toggle:3)"


def test_a_watch_is_rendered_in_present() -> None:
    block = render.events_block_markdown(_event_parts(name="vigilar", description="c:/descargas", detail=""), False, 0)
    assert block == "👁 Vigila c:/descargas  [ver detalle](toggle:0)"


def test_a_list_without_detail_does_not_leave_a_hanging_separator() -> None:
    block = render.events_block_markdown(
        _event_parts(name="listar_eventos", description="3 eventos", detail=""), False, 0
    )
    assert block == "📋 Listó 3 eventos  [ver detalle](toggle:0)"


def test_an_event_that_was_not_created_is_rendered_strikethrough_with_its_reason() -> None:
    block = render.events_block_markdown(
        _event_parts(
            name="vigilar",
            description="c:/descargas",
            detail="",
            reason="hace falta «Permitir siempre»",
        ),
        False,
        0,
    )
    assert block == ("🚫 No vigila c:/descargas · hace falta «Permitir siempre»  [ver detalle](toggle:0)")


def test_cancel_rendering_of_its_own_icon() -> None:
    block = render.events_block_markdown(
        _event_parts(name="cancelar_evento", description="c:/descargas", detail=""), False, 0
    )
    assert block == "🗑 Canceló c:/descargas  [ver detalle](toggle:0)"


def test_the_expanded_detail_is_the_echo_read_by_the_model() -> None:
    block = render.events_block_markdown(_event_parts(), True, 0)
    assert "[ocultar](toggle:0)" in block
    assert f"> Programado (#1): {ECHO_REMINDER} — «la medicación»" in block


def test_a_turn_with_two_events_renders_two_lines() -> None:
    parts = (
        *_event_parts(id_="e1"),
        *_event_parts(id_="e2", name="vigilar", description="c:/descargas", detail=""),
    )
    block = render.events_block_markdown(parts, False, 0)
    assert block.count("[ver detalle](toggle:0)") == 2
    assert block.startswith("⏰ Programó")
    assert "👁 Vigila c:/descargas" in block


def test_message_without_events_does_not_render_block() -> None:
    assert render.events_block_markdown(_parts(), False, 0) == ""
    assert render.events_block_markdown(_file_parts(), False, 0) == ""


def test_the_terminal_line_and_the_collapse_of_an_event_count_the_same() -> None:
    block = render.events_block_markdown(
        _event_parts(name="vigilar", description="c:/descargas", detail="las facturas"),
        False,
        0,
    )
    collapsed = block.removesuffix("  [ver detalle](toggle:0)")
    assert collapsed != block
    assert render.event_line("vigilar", "c:/descargas", "las facturas", "") == collapsed

    blocked_block = render.events_block_markdown(
        _event_parts(name="vigilar", description="c:/x", detail="", reason="lo denegaste"),
        False,
        0,
    )
    collapsed_denied = blocked_block.removesuffix("  [ver detalle](toggle:0)")
    assert render.event_line("vigilar", "c:/x", "", "lo denegaste") == collapsed_denied
    assert collapsed_denied.startswith("🚫 No vigila")

    block_link = render.events_block_markdown(_event_parts(description="[x](y)", detail="hola"), False, 0)
    collapsed_link = block_link.removesuffix("  [ver detalle](toggle:0)")
    assert "\\[x\\]\\(y\\)" in collapsed_link
    assert "[x](y)" not in collapsed_link
    assert "[x](y)" in render.event_line("programar_recordatorio", "[x](y)", "hola", "")


def test_event_reason_also_gets_neutralized() -> None:
    block = render.events_block_markdown(
        _event_parts(name="vigilar", description="c:/x", detail="", reason="[x](y)"),
        False,
        0,
    )
    assert "\\[x\\]\\(y\\)" in block
    assert "[x](y)" not in block.removesuffix("  [ver detalle](toggle:0)")


def test_the_description_of_a_neutralizes_invisible_events() -> None:
    hostile = "c:/avisar\u202e\u200bcarpeta"
    block = render.events_block_markdown(_event_parts(name="vigilar", description=hostile, detail=""), False, 0)
    assert "\u202e" not in block
    assert "\u200b" not in block


def test_neutral_event_reason_cancels_invisible_events() -> None:
    hostile = "lo denegaste\u202e\u200b"
    block = render.events_block_markdown(
        _event_parts(name="vigilar", description="c:/x", detail="", reason=hostile),
        False,
        0,
    )
    assert "\u202e" not in block
    assert "\u200b" not in block


def test_line_event_tolerates_an_unknown_tool_name() -> None:
    line = render.event_line("una_herramienta_futura", "algo", "detalle", "")
    assert line == f"{render.GENERIC_EVENT_ICON} una_herramienta_futura algo · detalle"

    denied = render.event_line("otra_desconocida", "algo", "", "no se pudo")
    assert denied == f"{render.DENIED_ICON} No otra_desconocida algo · no se pudo"


def test_the_body_renders_consultation_file_and_event_at_once() -> None:
    message = _message(content=(*_parts(), *_file_parts(id_="f1"), *_event_parts()))
    body = render.body_markdown(message)
    assert "⇗ Salió del equipo" in body
    assert "📄 Leyó c:/notas\\.txt" in body
    assert "⏰ Programó jueves 3 de septiembre" in body


def test_the_json_evento_keys_are_those_written_by_the_agent() -> None:
    from proyecto_y.orchestration.agent import _event_json
    from proyecto_y.tools.events import (
        EVENTS_TOOLS_OF,
        SCHEDULE_NAME,
        EventAction,
    )

    assert render.EVENTS_NAMES == EVENTS_TOOLS_OF
    action = EventAction(
        tool=SCHEDULE_NAME,
        description=ECHO_REMINDER,
        detail="la medicación",
        reason="",
    )
    echo = f"Programado (#1): {ECHO_REMINDER} — «la medicación»"
    parts = (
        ToolUsePart(id="e1", name=SCHEDULE_NAME, input={"texto": "la medicación"}),
        ToolResultPart(tool_use_id="e1", content=_event_json(action, echo)),
    )
    block = render.events_block_markdown(parts, True, 0)
    assert block.startswith(f"⏰ Programó {ECHO_ESCAPED} · la medicación")
    assert f"> {echo}" in block


FIRING_MOMENT = datetime(2026, 9, 4, 14, 0, tzinfo=UTC)
ECHO_FIRING = "jueves 3 de septiembre, 09:00 (UTC), una vez"
ECHO_FIRING_ESCAPED = "jueves 3 de septiembre, 09:00 \\(UTC\\), una vez"


def _part_firing(
    kind: str = "recordatorio",
    text: str = "tomar el jarabe",
    detail: str = ECHO_FIRING,
    lost: bool = False,
) -> EventPart:
    return EventPart(
        kind=kind,
        text=text,
        detail=detail,
        moment=FIRING_MOMENT,
        for_model="[resultado de sistema:recordatorio — lo que lee el modelo]",
        lost=lost,
    )


def _message_firing(**changes: object) -> Message:
    return Message(
        role=Role.USER,
        content=(_part_firing(**changes),),  # type: ignore[arg-type]
        created_at=FIRING_MOMENT,
        status=MessageStatus.COMPLETE,
    )


def _firing(**changes: object) -> FiredEvent:
    base: dict[str, object] = {
        "event_id": 7,
        "conv_id": 1,
        "kind": "recordatorio",
        "text": "tomar el jarabe",
        "detail": ECHO_FIRING,
        "moment": FIRING_MOMENT,
        "lost": False,
    }
    base.update(changes)
    return FiredEvent(**base)  # type: ignore[arg-type]


def test_reminder_firing_collapses_to_icon_text_and_detail() -> None:
    block = render.firing_block_markdown((_part_firing(),))
    assert block == f"⏰ tomar el jarabe · {ECHO_FIRING_ESCAPED}"


@pytest.mark.parametrize(
    ("kind", "icon"),
    [
        ("recordatorio", "⏰"),
        ("carpeta", "👁"),
        ("usb", "🔌"),
        ("energia", "🔋"),
        ("otro-de-otra-version", "•"),
    ],
)
def test_each_event_type_carries_its_icon(kind: str, icon: str) -> None:
    assert render.type_icon_of(kind) == icon
    assert render.firing_block_markdown((_part_firing(kind=kind),)).startswith(f"{icon} ")


def test_a_textless_watch_does_not_leave_a_separator_hanging() -> None:
    block = render.firing_block_markdown(
        (_part_firing(kind="carpeta", text="", detail="C:/descargas · 1 cambio: factura.pdf"),)
    )
    assert block == "👁 C:/descargas · 1 cambio: factura\\.pdf"


def test_no_text_or_detail_leaves_icon_only() -> None:
    assert render.firing_block_markdown((_part_firing(text="", detail=""),)) == "⏰"


def test_body_of_a_firing_message_is_its_block() -> None:
    message = _message_firing()
    assert render.body_markdown(message) == render.firing_block_markdown(message.content)
    assert render.body_markdown(message) != ""


def test_two_fires_in_same_message_draw_two_lines() -> None:
    block = render.firing_block_markdown((_part_firing(), _part_firing(kind="usb")))
    assert block.count("\n\n") == 1
    assert block.startswith("⏰ ")
    assert "\n\n🔌 " in block


def test_message_without_event_does_not_render_firing_block() -> None:
    assert render.firing_block_markdown(_parts()) == ""
    assert render.firing_block_markdown(_event_parts()) == ""
    assert render.is_firing(_message()) is False
    assert render.is_missed_firing(_message()) is False


def test_the_header_of_a_firing_says_system_and_not_you() -> None:
    assert render.header(_message_firing(), FIRING_MOMENT).who == "Sistema"
    assert render.header(_message(role=Role.USER), FIRING_MOMENT).who == "Tú"


def test_lost_firing_is_recognized_and_teaches_the_time_it_was() -> None:
    detail = f"{ECHO_FIRING} · perdido: eran las 09:00"
    message = _message_firing(lost=True, detail=detail)
    assert render.is_firing(message) is True
    assert render.is_missed_firing(message) is True
    assert render.is_missed_firing(_message_firing()) is False
    assert "perdido: eran las 09:00" in render.body_markdown(message)


def test_text_and_firing_detail_are_neutralized() -> None:
    block = render.firing_block_markdown((_part_firing(text="hola\u202emundo", detail="[pincha](http://evil)"),))
    assert "\u202e" not in block
    assert "holamundo" in block
    assert "[pincha](http://evil)" not in block
    assert "\\[pincha\\]\\(http://evil\\)" in block


def test_the_terminal_line_and_the_block_of_a_firing_line_count_the_same() -> None:
    assert render.fired_event_line("recordatorio", "tomar el jarabe", "a las 09:00") == (
        render.firing_block_markdown((_part_firing(detail="a las 09:00"),))
    )
    assert render.fired_event_line("carpeta", "", "C:/x · 1 cambio: a.txt") == ("👁 C:/x · 1 cambio: a.txt")
    assert "[x](y)" in render.fired_event_line("usb", "[x](y)", "")
    lost = "perdido: eran las 09:00"
    assert render.fired_event_line("recordatorio", "tomar el jarabe", lost) == (
        render.firing_block_markdown((_part_firing(detail=lost, lost=True),))
    )
    assert render.fired_event_line("recordatorio", "tomar el jarabe", lost) == (
        "⏰ tomar el jarabe · perdido: eran las 09:00"
    )


def test_the_live_firing_message_renders_like_the_persisted_part() -> None:
    firing = _firing(lost=True, detail=f"{ECHO_FIRING} · perdido: eran las 09:00")
    persisted = _message_firing(lost=True, detail=f"{ECHO_FIRING} · perdido: eran las 09:00")

    live = render.firing_message(firing)

    assert render.header(live, FIRING_MOMENT) == render.header(persisted, FIRING_MOMENT)
    assert render.body_markdown(live) == render.body_markdown(persisted)
    assert render.is_missed_firing(live) is render.is_missed_firing(persisted) is True
    assert live.created_at == firing.moment
    assert live.role is Role.USER


def test_the_system_note_is_a_system_message_in_italics() -> None:
    note = render.system_note("Sigo en la bandeja", FIRING_MOMENT)
    assert note.role is Role.SYSTEM
    assert note.created_at == FIRING_MOMENT
    assert render.body_markdown(note) == "*Sigo en la bandeja*"
    assert render.header(note, FIRING_MOMENT).who == "Sistema"
    assert render.is_firing(note) is False


def test_as_literal_text_also_escapes_shape() -> None:
    assert render.as_literal_text("*hola* # no") == "\\*hola\\* \\# no"
    assert render.as_literal_text("_x_ `y`") == "\\_x\\_ \\`y\\`"
    assert render.as_literal_text("~~tachado~~") == "\\~\\~tachado\\~\\~"


def test_as_literal_text_escapes_what_opens_block() -> None:
    assert render.as_literal_text("> cita") == "\\> cita"
    assert render.as_literal_text("- item") == "\\- item"
    assert render.as_literal_text("1. item") == "1\\. item"
    assert render.as_literal_text("+ item") == "\\+ item"


def test_as_literal_text_continues_covering_links() -> None:
    assert render.as_literal_text("[pincha](http://evil)") == "\\[pincha\\]\\(http://evil\\)"


def test_as_literal_text_unarms_bare_url_by_dot() -> None:
    assert render.as_literal_text("http://evil.example/x") == "http://evil\\.example/x"
    assert render.as_literal_text("www.evil.example") == "www\\.evil\\.example"
    assert render.as_literal_text("a@evil.example") == "a@evil\\.example"


def test_as_literal_text_does_not_escape_twice_inverted_bar() -> None:
    assert render.as_literal_text("a\\b") == "a\\\\b"


MEMORY_DATE = "12/07/2026"
FRAGMENT_DATE = "05/07/2026"
EXCERPT = "Usuario: ¿dónde dejé las llaves?\nAsistente: en el cajón"


def _memory_part_of(
    memories: tuple[SeenMemory, ...] = (),
    fragments: tuple[SeenFragment, ...] = (),
    no_vectors: bool = False,
    trimmed_items: int = 0,
    documents: tuple[SeenChunk, ...] = (),
) -> MemoryPart:
    return MemoryPart(
        memories=memories,
        fragments=fragments,
        documents=documents,
        no_vectors=no_vectors,
        trimmed_items=trimmed_items,
    )


def _memory_item(number: int = 7, origin: str = USER_ORIGIN, text: str = "prefiere el café solo") -> SeenMemory:
    return SeenMemory(number, origin, MEMORY_DATE, text)


def _fragment(title: str = "Casa", excerpt: str = EXCERPT) -> SeenFragment:
    return SeenFragment(title, FRAGMENT_DATE, excerpt)


def test_the_memory_line_counts_memories_and_fragments() -> None:
    assert render.memory_line(2, 3, 0, no_vectors=False, trimmed_items=0) == "🧠 2 recuerdos · 3 fragmentos"


def test_the_memory_line_sets_the_singulares() -> None:
    assert render.memory_line(1, 1, 0, no_vectors=False, trimmed_items=0) == "🧠 1 recuerdo · 1 fragmento"


def test_a_local_turn_without_fragments_still_counts_memories() -> None:
    assert render.memory_line(2, 0, 0, no_vectors=False, trimmed_items=0) == "🧠 2 recuerdos · 0 fragmentos"


def test_without_vectors_it_speaks_on_the_line() -> None:
    assert render.memory_line(2, 3, 0, no_vectors=True, trimmed_items=0) == (
        "🧠 2 recuerdos · 3 fragmentos · sin vectores este turno"
    )


def test_what_did_not_fit_is_said_on_the_line() -> None:
    assert (
        render.memory_line(2, 3, 0, no_vectors=False, trimmed_items=3)
        == "🧠 2 recuerdos · 3 fragmentos · 3 más no caben"
    )


def test_without_vectors_it_moves_forward_on_what_did_not_fit() -> None:
    assert render.memory_line(2, 3, 0, no_vectors=True, trimmed_items=4) == (
        "🧠 2 recuerdos · 3 fragmentos · sin vectores este turno · 4 más no caben"
    )


def test_a_turn_without_memory_says_nothing() -> None:
    assert render.memory_line(0, 0, 0, no_vectors=False, trimmed_items=0) == ""


def test_a_turn_without_memory_can_have_queue_just_like() -> None:
    assert render.memory_line(0, 0, 0, no_vectors=True, trimmed_items=0) == ("🧠 sin vectores este turno")


def test_memory_block_collapses_on_line_with_its_anchor() -> None:
    block = render.collapsible_block_markdown(
        (_memory_part_of(memories=(_memory_item(),), fragments=(_fragment(),)),), False, 4
    )
    assert block == "[▸ 🧠 1 recuerdo · 1 fragmento](plegar:4)"
    line = render.memory_line(1, 1, 0, no_vectors=False, trimmed_items=0)
    assert block == f"[▸ {line}](plegar:4)"


def test_expanded_memory_block_lists_memories_and_fragments() -> None:
    block = render.collapsible_block_markdown(
        (
            _memory_part_of(
                memories=(
                    _memory_item(),
                    _memory_item(number=9, origin=ASSISTANT_ORIGIN, text="vive en Vigo"),
                ),
                fragments=(_fragment(),),
            ),
        ),
        True,
        4,
    )
    assert block.startswith("[▾ 🧠 2 recuerdos · 1 fragmento](plegar:4)\n\n**Memoria y documentos**\n\n")
    assert f"- #7 (tú, {MEMORY_DATE}) prefiere el café solo" in block
    assert f"- #9 (asistente, {MEMORY_DATE}) vive en Vigo" in block
    assert f"— «Casa», {FRAGMENT_DATE}" in block
    assert "> Usuario: ¿dónde dejé las llaves?\n> Asistente: en el cajón" in block


def test_memory_block_without_fragments_does_not_leave_gaps() -> None:
    block = render.collapsible_block_markdown((_memory_part_of(memories=(_memory_item(),)),), True, 0)
    assert "\n\n\n" not in block
    assert block.endswith("prefiere el café solo")


def test_memory_block_without_memories_does_not_leave_gaps() -> None:
    block = render.collapsible_block_markdown((_memory_part_of(fragments=(_fragment(),)),), True, 0)
    assert "\n\n\n" not in block
    assert f"**Memoria y documentos**\n\n— «Casa», {FRAGMENT_DATE}" in block


def test_empty_memory_block_offers_no_expand() -> None:
    part = _memory_part_of(no_vectors=True)
    assert render.collapsible_block_markdown((part,), False, 3) == "🧠 sin vectores este turno"
    assert render.collapsible_block_markdown((part,), True, 3) == "🧠 sin vectores este turno"


def test_memory_text_does_not_convert_to_a_live_link() -> None:
    block = render.collapsible_block_markdown(
        (_memory_part_of(memories=(_memory_item(text="[pincha](http://evil)"),)),), True, 0
    )
    assert "\\[pincha\\]\\(http://evil\\)" in block
    assert "[pincha](http://evil)" not in block


def test_fragment_title_does_not_convert_to_live_link() -> None:
    block = render.collapsible_block_markdown(
        (_memory_part_of(fragments=(_fragment(title="[pincha](http://evil)"),)),), True, 0
    )
    assert "\\[pincha\\]\\(http://evil\\)" in block
    assert "[pincha](http://evil)" not in block


def test_an_empty_message_without_memory_does_not_render_memory_block() -> None:
    assert render.collapsible_block_markdown(_parts(), False, 0) == ""
    assert render.collapsible_block_markdown((), False, 0) == ""


def test_memory_action_line_says_the_number_and_the_text() -> None:
    assert render.memory_action_line("recordar", 14, "x", "") == "🧠 Recordado #14: «x»"
    assert render.memory_action_line("olvidar", 12, "x", "") == "🧠 Olvidado #12: «x»"


def test_a_memory_action_with_reason_says_it_was_not_done() -> None:
    assert render.memory_action_line("recordar", 0, "", "ya lo tenía") == ("🧠 No recordado · ya lo tenía")
    assert render.memory_action_line("olvidar", 0, "", "no hay ningún recuerdo #99") == (
        "🧠 No olvidado · no hay ningún recuerdo #99"
    )


def _memory_parts(
    operation: str = "recordar",
    id_: str = "m1",
    number: int = 14,
    text: str = "prefiere el café solo",
    reason: str = "",
) -> tuple[ContentPart, ...]:
    data = {"operacion": operation, "numero": number, "texto": text, "motivo": reason}
    return (
        ToolUsePart(id=id_, name=operation, input={"texto": text}),
        ToolResultPart(
            tool_use_id=id_,
            content=json.dumps(data, ensure_ascii=False),
            is_error=bool(reason),
        ),
    )


def test_the_actions_block_renders_the_line_with_its_undo() -> None:
    block = render.memory_actions_block_markdown(_memory_parts(), frozenset())
    assert block == "🧠 Recordado #14: «prefiere el café solo» · [deshacer](deshacer:recordar:14)"


def test_a_forgetfulness_can_also_be_undone() -> None:
    block = render.memory_actions_block_markdown(
        _memory_parts(operation="olvidar", number=12, text="vive en Vigo"), frozenset()
    )
    assert block == "🧠 Olvidado #12: «vive en Vigo» · [deshacer](deshacer:olvidar:12)"


def test_a_discarded_action_loses_its_anchor() -> None:
    block = render.memory_actions_block_markdown(_memory_parts(), frozenset({("recordar", 14)}))
    assert block == "🧠 Recordado #14: «prefiere el café solo» · (deshecho)"
    assert "deshacer:" not in block


def test_the_waste_distinguishes_the_operation_also_from_the_number() -> None:
    parts = (
        *_memory_parts(id_="m1"),
        *_memory_parts(id_="m2", operation="olvidar", number=14, text="vive en Vigo"),
    )
    block = render.memory_actions_block_markdown(parts, frozenset({("recordar", 14)}))
    assert "🧠 Recordado #14: «prefiere el café solo» · (deshecho)" in block
    assert "🧠 Olvidado #14: «vive en Vigo» · [deshacer](deshacer:olvidar:14)" in block


def test_an_action_that_was_not_done_does_not_offer_to_undo_it() -> None:
    block = render.memory_actions_block_markdown(
        _memory_parts(number=0, text="", reason="ya lo tenías guardado"), frozenset()
    )
    assert block == "🧠 No recordado · ya lo tenías guardado"
    assert "deshacer" not in block


def test_a_turn_with_two_memory_actions_renders_two_lines() -> None:
    parts = (
        *_memory_parts(id_="m1"),
        *_memory_parts(id_="m2", operation="olvidar", number=3, text="algo viejo"),
    )
    block = render.memory_actions_block_markdown(parts, frozenset())
    assert block.count("\n\n") == 1
    assert block.startswith("🧠 Recordado #14")
    assert "🧠 Olvidado #3: «algo viejo»" in block


def test_message_without_memory_actions_does_not_render_block() -> None:
    assert render.memory_actions_block_markdown(_parts(), frozenset()) == ""
    assert render.memory_actions_block_markdown(_file_parts(), frozenset()) == ""
    assert render.memory_actions_block_markdown(_event_parts(), frozenset()) == ""


def test_memory_action_text_does_not_render_a_live_link() -> None:
    block = render.memory_actions_block_markdown(_memory_parts(text="[pincha](http://evil)"), frozenset())
    assert "\\[pincha\\]\\(http://evil\\)" in block
    assert "[pincha](http://evil)" not in block


def test_the_reason_a_memory_action_does_not_render_a_live_link() -> None:
    block = render.memory_actions_block_markdown(_memory_parts(reason="[pincha](http://evil)"), frozenset())
    assert "\\[pincha\\]\\(http://evil\\)" in block
    assert "[pincha](http://evil)" not in block


def test_memory_json_text_becomes_visible() -> None:
    block = render.memory_actions_block_markdown(_memory_parts(text="hola\x07mundo"), frozenset())
    assert "\x07" not in block
    assert "hola␇mundo" in block


def test_memory_json_text_loses_bidirectionality() -> None:
    block = render.memory_actions_block_markdown(_memory_parts(text="cobra 10‮€ al mes"), frozenset())
    assert "‮" not in block
    assert "cobra 10€ al mes" in block


def test_live_line_of_a_memory_action_loses_the_bidi() -> None:
    line = render.memory_action_line("recordar", 14, "cobra 10‮€ al mes", "", neutralize=True)
    assert "‮" not in line
    assert "cobra 10€ al mes" in line


def test_the_reason_the_memory_json_passes_through_visible() -> None:
    block = render.memory_actions_block_markdown(_memory_parts(reason="falló\x07la base"), frozenset())
    assert "\x07" not in block
    assert "falló␇la base" in block


def test_the_terminal_line_and_the_collapse_of_a_memory_action_count_the_same() -> None:
    block = render.memory_actions_block_markdown(_memory_parts(), frozenset())
    line = render.memory_action_line("recordar", 14, "prefiere el café solo", "")
    assert block.startswith(line)
    assert block == f"{line} · [deshacer](deshacer:recordar:14)"

    denied = render.memory_actions_block_markdown(_memory_parts(number=0, text="", reason="ya lo tenías"), frozenset())
    assert denied == render.memory_action_line("recordar", 0, "", "ya lo tenías")

    assert "[x](y)" in render.memory_action_line("recordar", 1, "[x](y)", "")


def test_memory_with_anchor_renders_what_the_block_paints() -> None:
    is_empty = _memory_part_of()
    assert render.anchored_memory(is_empty) is False
    assert "](" not in render.collapsible_block_markdown((is_empty,), False, 0)

    with_memory = _memory_part_of(memories=(_memory_item(),))
    assert render.anchored_memory(with_memory) is True
    assert "](" in render.collapsible_block_markdown((with_memory,), False, 0)

    with_fragment = _memory_part_of(fragments=(_fragment(),))
    assert render.anchored_memory(with_fragment) is True
    assert "](" in render.collapsible_block_markdown((with_fragment,), False, 0)


def test_memory_action_with_anchor_says_what_the_block_renders() -> None:
    assert render.anchored_memory_action(14, "") is True
    assert "](deshacer:" in render.memory_actions_block_markdown(_memory_parts(), frozenset())

    assert render.anchored_memory_action(0, "ya lo tenías") is False
    denied = render.memory_actions_block_markdown(_memory_parts(number=0, text="", reason="ya lo tenías"), frozenset())
    assert "](deshacer:" not in denied

    assert render.anchored_memory_action(None, "") is False
    assert render.anchored_memory_action(0, "") is False
    no_number = render.memory_actions_block_markdown(_memory_parts(number=0), frozenset())
    assert "](deshacer:" not in no_number


def test_neutralized_eco_line_grants_no_link_or_control() -> None:
    line = render.memory_action_line("recordar", 1, "pulsa [x](y)\x07 aquí", "", neutralize=True)

    assert "[x](y)" not in line
    assert "\x07" not in line
    assert "pulsa" in line and "aquí" in line

    reason = render.memory_action_line("recordar", 0, "", "falló [x](y)", neutralize=True)
    assert "[x](y)" not in reason


def test_the_body_renders_the_memory_in_front_and_actions_before_the_text() -> None:
    message = _message(
        content=(
            _memory_part_of(memories=(_memory_item(),)),
            *_memory_parts(),
            TextPart("la respuesta"),
        )
    )
    body = render.body_markdown(message)
    assert body.index("🧠 1 recuerdo") < body.index("🧠 Recordado #14")
    assert body.index("🧠 Recordado #14") < body.index("la respuesta")


def test_the_body_renders_the_five_families_at_once() -> None:
    message = _message(
        content=(
            _memory_part_of(memories=(_memory_item(),)),
            *_parts(),
            *_file_parts(id_="f1"),
            *_event_parts(),
            *_memory_parts(),
        )
    )
    body = render.body_markdown(message)
    assert body.index("🧠 1 recuerdo") < body.index("⇗ Salió del equipo")
    assert body.index("⇗ Salió del equipo") < body.index("📄 Leyó c:/notas\\.txt")
    assert body.index("📄 Leyó c:/notas\\.txt") < body.index("⏰ Programó")
    assert body.index("⏰ Programó") < body.index("🧠 Recordado #14")


def test_the_body_resends_the_discarded_to_the_action_block() -> None:
    message = _message(content=(*_memory_parts(), TextPart("la respuesta")))
    body = render.body_markdown(message, False, 0, frozenset({("recordar", 14)}))
    assert "(deshecho)" in body
    assert "deshacer:recordar:14" not in body


def test_the_body_without_discarded_continues_offering_the_link() -> None:
    message = _message(content=(*_memory_parts(), TextPart("la respuesta")))
    assert "[deshacer](deshacer:recordar:14)" in render.body_markdown(message)


def test_memory_action_line_accepts_not_knowing_the_number() -> None:
    assert render.memory_action_line("recordar", None, "x", "") == (f"🧠 Recordado #{render.SCRIPT}: «x»")


def test_memory_action_line_tolerates_an_unknown_operation() -> None:
    assert render.memory_action_line("archivar", 3, "x", "") == "🧠 Hecho #3: «x»"
    assert render.memory_action_line("archivar", 0, "", "no se pudo") == ("🧠 No hecho · no se pudo")


def test_an_action_without_a_number_does_not_offer_to_undo_it() -> None:
    parts = (
        ToolUsePart(id="m1", name="recordar", input={"texto": "x"}),
        ToolResultPart(
            tool_use_id="m1",
            content=json.dumps({"operacion": "recordar", "texto": "x", "motivo": ""}),
        ),
    )
    block = render.memory_actions_block_markdown(parts, frozenset())
    assert block == f"🧠 Recordado #{render.SCRIPT}: «x»"
    assert "deshacer" not in block


def test_an_action_with_an_impossible_number_does_not_offer_to_undo_it() -> None:
    for impossible in (0, -3):
        block = render.memory_actions_block_markdown(_memory_parts(number=impossible), frozenset())
        assert block == f"🧠 Recordado #{render.SCRIPT}: «prefiere el café solo»"
        assert "deshacer" not in block


def test_an_action_with_broken_json_does_not_offer_undo() -> None:
    parts = (
        ToolUsePart(id="m1", name="olvidar", input={"numero": 3}),
        ToolResultPart(tool_use_id="m1", content="Olvidado (#3): «algo»"),
    )
    block = render.memory_actions_block_markdown(parts, frozenset())
    assert block == f"🧠 Olvidado #{render.SCRIPT}: «»"
    assert "deshacer" not in block


def test_an_action_without_a_number_is_not_marked_as_undone() -> None:
    parts = (
        ToolUsePart(id="m1", name="recordar", input={"texto": "x"}),
        ToolResultPart(
            tool_use_id="m1",
            content=json.dumps({"operacion": "recordar", "numero": 0, "texto": "x"}),
        ),
    )
    block = render.memory_actions_block_markdown(parts, frozenset({("recordar", 0)}))
    assert render.UNDONE_TEXT not in block


def test_the_origin_of_a_memory_exits_from_the_domain_constant() -> None:
    block = render.collapsible_block_markdown(
        (
            _memory_part_of(
                memories=(
                    _memory_item(number=1, origin=USER_ORIGIN, text="mio"),
                    _memory_item(number=2, origin=ASSISTANT_ORIGIN, text="suyo"),
                )
            ),
        ),
        True,
        0,
    )
    assert "#1 (tú, " in block
    assert "#2 (asistente, " in block


def test_memory_actions_collects_pairs_from_entire_history() -> None:
    messages = [
        _message(content=(*_memory_parts(), TextPart("uno"))),
        _message(content=(TextPart("sin nada"),)),
        _message(
            content=(
                *_memory_parts(id_="m2", operation="olvidar", number=3, text="viejo"),
                TextPart("dos"),
            )
        ),
    ]
    assert render.memory_actions(messages) == frozenset({("recordar", 14), ("olvidar", 3)})


def test_memory_actions_excludes_what_was_not_done() -> None:
    messages = [_message(content=(*_memory_parts(reason="ya lo tenías"), TextPart("x")))]
    assert render.memory_actions(messages) == frozenset()


def test_memory_actions_excludes_impossible_numbers() -> None:
    messages = [
        _message(content=(*_memory_parts(number=0),)),
        _message(content=(*_memory_parts(id_="m2", number=-1),)),
        _message(
            content=(
                ToolUsePart(id="m3", name="recordar", input={"texto": "x"}),
                ToolResultPart(tool_use_id="m3", content="no soy json"),
            )
        ),
    ]
    assert render.memory_actions(messages) == frozenset()


def test_memory_actions_ignores_other_tools() -> None:
    disguised = (
        ToolUsePart(id="x1", name="leer_fichero", input={}),
        ToolResultPart(
            tool_use_id="x1",
            content=json.dumps({"numero": 14, "texto": "x", "motivo": ""}),
        ),
    )
    messages = [
        _message(content=(*_parts(), *_file_parts(), *_event_parts())),
        _message(content=disguised),
    ]
    assert render.memory_actions(messages) == frozenset()
    assert render.memory_actions([]) == frozenset()
    with_memory = [*messages, _message(content=(*_memory_parts(),))]
    assert all(op in render.MEMORY_NAMES for op, _ in render.memory_actions(with_memory))
    assert render.memory_actions(with_memory) == frozenset({("recordar", 14)})


def test_memory_json_keys_are_those_written_by_the_agent() -> None:
    from proyecto_y.domain.streaming import MemoryActionDone
    from proyecto_y.memory.tools import (
        FORGET_NAME,
        MEMORY_TOOLS,
        REMEMBER_NAME,
    )
    from proyecto_y.orchestration.agent import _memory_json

    assert render.REMEMBER_NAME == REMEMBER_NAME
    assert render.FORGET_NAME == FORGET_NAME
    assert frozenset(render.MEMORY_NAMES) == MEMORY_TOOLS

    action = MemoryActionDone(REMEMBER_NAME, 14, "prefiere el café solo", "")
    parts = (
        ToolUsePart(id="m1", name=REMEMBER_NAME, input={"texto": action.text}),
        ToolResultPart(tool_use_id="m1", content=_memory_json(action)),
    )
    block = render.memory_actions_block_markdown(parts, frozenset())
    assert block.startswith("🧠 Recordado #14: «prefiere el café solo»")
    assert block.endswith("[deshacer](deshacer:recordar:14)")


CHUNK_CHUNK = "La fianza es de dos mensualidades\ny se devuelve al terminar"


def _chunk(
    document_id: int = 7,
    file: str = "contrato.pdf",
    where: str = "p. 3",
    excerpt: str = CHUNK_CHUNK,
    section: str = "Fianza",
) -> SeenChunk:
    return SeenChunk(document_id, file, where, excerpt, section)


def test_the_memory_line_counts_documents_too() -> None:
    assert (
        render.memory_line(2, 3, 2, no_vectors=False, trimmed_items=0) == "🧠 2 recuerdos · 3 fragmentos · 2 documentos"
    )


def test_the_memory_line_sets_the_singular_of_document() -> None:
    assert render.memory_line(1, 1, 1, no_vectors=False, trimmed_items=0) == "🧠 1 recuerdo · 1 fragmento · 1 documento"


@pytest.mark.parametrize(
    ("memories", "fragments", "no_vectors", "trimmed_items", "expected"),
    [
        (2, 3, False, 0, "🧠 2 recuerdos · 3 fragmentos"),
        (1, 1, False, 0, "🧠 1 recuerdo · 1 fragmento"),
        (2, 0, False, 0, "🧠 2 recuerdos · 0 fragmentos"),
        (2, 3, True, 0, "🧠 2 recuerdos · 3 fragmentos · sin vectores este turno"),
        (2, 3, False, 3, "🧠 2 recuerdos · 3 fragmentos · 3 más no caben"),
        (2, 3, True, 4, "🧠 2 recuerdos · 3 fragmentos · sin vectores este turno · 4 más no caben"),
    ],
)
def test_no_documents_line_says_letter_by_letter_what_it_said_in_the_4_a(
    memories: int, fragments: int, no_vectors: bool, trimmed_items: int, expected: str
) -> None:
    line = render.memory_line(memories, fragments, 0, no_vectors=no_vectors, trimmed_items=trimmed_items)
    assert line == expected
    assert "documento" not in line


@pytest.mark.parametrize(("no_vectors", "expected"), [(False, ""), (True, "🧠 sin vectores este turno")])
def test_no_digits_line_only_says_degradation_never_documents(no_vectors: bool, expected: str) -> None:
    line = render.memory_line(0, 0, 0, no_vectors=no_vectors, trimmed_items=0)
    assert line == expected
    assert "documento" not in line


def test_a_turn_with_only_documents_does_not_say_that_memory_was_absent() -> None:
    assert (
        render.memory_line(0, 0, 2, no_vectors=False, trimmed_items=0) == "🧠 0 recuerdos · 0 fragmentos · 2 documentos"
    )


def test_documents_go_after_fragments_and_before_the_tail() -> None:
    assert render.memory_line(2, 3, 1, no_vectors=True, trimmed_items=4) == (
        "🧠 2 recuerdos · 3 fragmentos · 1 documento · sin vectores este turno · 4 más no caben"
    )


def test_expanded_memory_block_lists_each_chunk_with_its_anchor() -> None:
    block = render.collapsible_block_markdown((_memory_part_of(documents=(_chunk(),)),), True, 4)

    assert block.startswith("[▾ 🧠 0 recuerdos · 0 fragmentos · 1 documento](plegar:4)")
    assert "— «contrato\\.pdf», p\\. 3 › Fianza  [abrir](abrir:7)" in block
    assert "> La fianza es de dos mensualidades\n> y se devuelve al terminar" in block


def test_a_chunk_without_a_section_does_not_leave_the_separator_hanging() -> None:
    block = render.collapsible_block_markdown(
        (_memory_part_of(documents=(_chunk(document_id=9, file="notas", where="l. 12-40", section=""),)),),
        True,
        0,
    )
    assert "— «notas», l\\. 12\\-40  [abrir](abrir:9)" in block
    assert "›" not in block


def test_chunk_rendered_with_front_file_of_where_and_section() -> None:
    block = render.collapsible_block_markdown(
        (_memory_part_of(documents=(_chunk(file="acta", where="p 3", section="Fianza"),)),),
        True,
        0,
    )
    frame = next(line for line in block.splitlines() if line.startswith("—"))
    assert frame.index("acta") < frame.index("p 3") < frame.index("Fianza")


def test_the_chunks_follow_the_memories_and_the_fragments() -> None:
    block = render.collapsible_block_markdown(
        (_memory_part_of(memories=(_memory_item(),), fragments=(_fragment(),), documents=(_chunk(),)),),
        True,
        0,
    )
    assert block.startswith("[▾ 🧠 1 recuerdo · 1 fragmento · 1 documento")
    assert block.index("prefiere el café solo") < block.index("«Casa»")
    assert block.index("«Casa»") < block.index("«contrato\\.pdf»")


def test_the_block_with_only_documents_doesnt_leave_gaps() -> None:
    block = render.collapsible_block_markdown((_memory_part_of(documents=(_chunk(),)),), True, 0)
    assert "\n\n\n" not in block
    assert "**Memoria y documentos**\n\n— «contrato\\.pdf»" in block


def test_collapsed_block_does_not_show_chunk_extract() -> None:
    block = render.collapsible_block_markdown((_memory_part_of(documents=(_chunk(),)),), False, 4)
    assert block == "[▸ 🧠 0 recuerdos · 0 fragmentos · 1 documento](plegar:4)"


def test_memory_with_anchor_counts_documents_too() -> None:
    with_chunk = _memory_part_of(documents=(_chunk(),))
    assert render.anchored_memory(with_chunk) is True
    assert "](plegar:0)" in render.collapsible_block_markdown((with_chunk,), False, 0)


def test_the_extract_from_a_chunk_does_not_convert_into_a_live_link() -> None:
    block = render.collapsible_block_markdown(
        (_memory_part_of(documents=(_chunk(excerpt="paga en http://evil.example/x y mira *esto*"),)),),
        True,
        0,
    )
    assert "http://evil\\.example/x" in block
    assert "http://evil.example/x" not in block
    assert "\\*esto\\*" in block


def test_the_chunk_file_and_section_do_not_remain_live() -> None:
    block = render.collapsible_block_markdown(
        (_memory_part_of(documents=(_chunk(file="[pincha](http://evil)", section="[o aquí](http://evil)"),)),),
        True,
        0,
    )
    assert block.count("\\[pincha\\]\\(http://evil\\)") == 1
    assert "[pincha](http://evil)" not in block
    assert "[o aquí](http://evil)" not in block


def test_the_anchor_of_a_chunk_carries_the_id_and_never_the_path() -> None:
    block = render.collapsible_block_markdown(
        (_memory_part_of(documents=(_chunk(document_id=7, file="c:/privado/contrato.pdf"),)),),
        True,
        0,
    )
    assert re.findall(r"\]\(abrir:([^)]*)\)", block) == ["7"]


def test_a_chunk_with_an_impossible_id_does_not_offer_to_open_it() -> None:
    for impossible in (0, -3):
        block = render.collapsible_block_markdown(
            (_memory_part_of(documents=(_chunk(document_id=impossible),)),), True, 0
        )
        assert "abrir:" not in block
        assert "— «contrato\\.pdf», p\\. 3 › Fianza" in block


def test_anchored_document_renders_block_content() -> None:
    assert render.document_with_anchor(7) is True
    assert render.document_with_anchor(1) is True
    assert render.document_with_anchor(0) is False
    assert render.document_with_anchor(-1) is False


def test_document_actions_collects_ids_from_all_history() -> None:
    messages = [
        _message(
            content=(
                _memory_part_of(documents=(_chunk(document_id=9, file="notas"),)),
                TextPart("uno"),
            )
        ),
        _message(content=(TextPart("sin nada"),)),
        _message(content=(_memory_part_of(documents=(_chunk(), _chunk())), TextPart("dos"))),
    ]
    assert render.document_actions(messages) == frozenset({7, 9})
    assert render.document_actions(messages[-1:]) == frozenset({7})


def test_document_actions_excludes_impossible_ids() -> None:
    messages = [
        _message(content=(_memory_part_of(documents=(_chunk(document_id=0),)),)),
        _message(content=(_memory_part_of(documents=(_chunk(document_id=-1),)),)),
    ]
    assert render.document_actions(messages) == frozenset()


def test_document_actions_ignore_what_is_not_a_chunk() -> None:
    messages = [
        _message(content=(*_parts(), *_file_parts(), *_memory_parts())),
        _message(content=(_memory_part_of(memories=(_memory_item(),), fragments=(_fragment(),)),)),
    ]
    assert render.document_actions(messages) == frozenset()
    assert render.document_actions([]) == frozenset()


def test_what_the_block_renders_is_what_the_sieve_allows_to_pass() -> None:
    message = _message(
        content=(
            _memory_part_of(documents=(_chunk(document_id=7), _chunk(document_id=0))),
            TextPart("la respuesta"),
        )
    )
    body = render.body_markdown(message, True, 0, open_collapsible=True)
    paintings = {int(id_) for id_ in re.findall(r"\]\(abrir:([0-9]+)\)", body)}
    assert paintings == render.document_actions([message]) == frozenset({7})


def _document_parts(
    name: str = "buscar_documentos",
    id_: str = "d1",
    consultation: str = "fianza",
    file: str = "",
    where: str = "",
    how_many: int = 3,
    reason: str = "",
) -> tuple[ContentPart, ...]:
    data = {
        "consulta": consultation,
        "fichero": file,
        "donde": where,
        "cuantos": how_many,
        "motivo": reason,
    }
    return (
        ToolUsePart(id=id_, name=name, input={"consulta": consultation}),
        ToolResultPart(
            tool_use_id=id_,
            content=json.dumps(data, ensure_ascii=False),
            is_error=bool(reason),
        ),
    )


def test_search_line_says_consultation_and_chunk_count() -> None:
    assert render.document_action_line(SEARCH_OPERATION, "fianza", "", "", 3, "") == ("📚 Buscó «fianza»: 3 trozos")


def test_search_for_a_single_chunk_goes_in_singular() -> None:
    assert render.document_action_line(SEARCH_OPERATION, "fianza", "", "", 1, "") == ("📚 Buscó «fianza»: 1 trozo")


def test_a_search_with_no_results_says_zero() -> None:
    assert render.document_action_line(SEARCH_OPERATION, "fianza", "", "", 0, "") == ("📚 Buscó «fianza»: 0 trozos")


def test_an_unreadable_search_without_count_does_not_invent_zero() -> None:
    assert render.document_action_line(SEARCH_OPERATION, "fianza", "", "", None, "") == ("📚 Buscó «fianza»")


def test_read_line_says_the_file_and_the_range() -> None:
    assert render.document_action_line(READ_OPERATION, "", "contrato.pdf", "p. 3-5", 0, "") == (
        "📚 Leyó contrato.pdf p. 3-5"
    )


def test_a_read_without_range_does_not_leave_a_gap_at_the_end() -> None:
    assert render.document_action_line(READ_OPERATION, "", "notas.txt", "", 0, "") == ("📚 Leyó notas.txt")


def test_denied_search_states_it_and_does_not_count_chunks() -> None:
    line = render.document_action_line(SEARCH_OPERATION, "fianza", "", "", 0, "no hay índice de documentos")
    assert line == "📚 No buscó «fianza» · no hay índice de documentos"
    assert "trozo" not in line


def test_a_denied_read_says_it_and_does_not_show_the_range() -> None:
    line = render.document_action_line(
        READ_OPERATION, "", "c:/otra/cosa.pdf", "p. 1", 0, "fuera de las carpetas; usa leer_fichero"
    )
    assert line == "📚 No leyó c:/otra/cosa.pdf · fuera de las carpetas; usa leer_fichero"


def test_the_document_line_without_readable_data_does_not_lie() -> None:
    assert render.document_action_line(SEARCH_OPERATION, "", "", "", 1, "") == (f"📚 Buscó «{render.SCRIPT}»: 1 trozo")
    assert render.document_action_line(READ_OPERATION, "", "", "", 0, "") == (f"📚 Leyó {render.SCRIPT}")


def test_action_line_for_document_tolerates_an_unknown_operation() -> None:
    assert render.document_action_line("resumir", "", "contrato.pdf", "p. 1", 0, "") == ("📚 Usó contrato.pdf p. 1")
    assert render.document_action_line("resumir", "", "contrato.pdf", "", 0, "no se pudo") == (
        "📚 No usó contrato.pdf · no se pudo"
    )


def test_the_neutralized_document_line_does_not_leave_a_link_or_control() -> None:
    line = render.document_action_line(SEARCH_OPERATION, "pulsa [x](y)\x07 aquí", "", "", 1, "", neutralize=True)
    assert "[x](y)" not in line
    assert "\x07" not in line
    assert "pulsa" in line and "aquí" in line

    reason = render.document_action_line(READ_OPERATION, "", "c:/x", "", 0, "falló [x](y)", neutralize=True)
    assert "[x](y)" not in reason


def test_the_documents_block_renders_the_search_and_reading() -> None:
    parts = (
        *_document_parts(),
        *_document_parts(
            name="leer_documento",
            id_="d2",
            consultation="",
            file="contrato.pdf",
            where="p. 3-5",
            how_many=0,
        ),
    )
    block = render.document_actions_block_markdown(parts)
    assert block.count("\n\n") == 1
    assert block.startswith("📚 Buscó «fianza»: 3 trozos")
    assert "📚 Leyó contrato\\.pdf p\\. 3\\-5" in block
    assert "Salió del equipo" not in block


def test_the_documents_block_doesnt_offer_expand_or_open() -> None:
    assert "](" not in render.document_actions_block_markdown(_document_parts())


def test_the_block_operation_exits_from_the_tool_name() -> None:
    parts = (
        ToolUsePart(id="d1", name="leer_documento", input={}),
        ToolResultPart(
            tool_use_id="d1",
            content=json.dumps({"operacion": "buscar", "fichero": "acta", "cuantos": 9}),
        ),
    )
    assert render.document_actions_block_markdown(parts) == "📚 Leyó acta"


def test_the_terminal_line_and_the_documents_block_line_count_the_same() -> None:
    block = render.document_actions_block_markdown(_document_parts(consultation="fianza"))
    assert block == render.document_action_line(SEARCH_OPERATION, "fianza", "", "", 3, "")

    read_item = render.document_actions_block_markdown(
        _document_parts(name="leer_documento", consultation="", file="acta", where="p 3", how_many=0)
    )
    assert read_item == render.document_action_line(READ_OPERATION, "", "acta", "p 3", 0, "")

    denied = render.document_actions_block_markdown(
        _document_parts(consultation="fianza", how_many=0, reason="no hay índice")
    )
    assert denied == render.document_action_line(SEARCH_OPERATION, "fianza", "", "", 0, "no hay índice")

    assert "[x](y)" in render.document_action_line(SEARCH_OPERATION, "[x](y)", "", "", 1, "")


def test_the_search_query_does_not_render_a_live_link() -> None:
    block = render.document_actions_block_markdown(_document_parts(consultation="[pincha](http://evil)"))
    assert "\\[pincha\\]\\(http://evil\\)" in block
    assert "[pincha](http://evil)" not in block


def test_document_json_texts_pass_through_visible() -> None:
    block = render.document_actions_block_markdown(
        _document_parts(consultation="fian\x07za", reason="falló\x07al leer")
    )
    assert "\x07" not in block
    assert "fian␇za" in block
    assert "falló␇al leer" in block


def test_degrade_json_of_broken_documents_without_blowing_up() -> None:
    parts = (
        ToolUsePart(id="d1", name="buscar_documentos", input={"consulta": "fianza"}),
        ToolResultPart(tool_use_id="d1", content="no soy json"),
    )
    assert render.document_actions_block_markdown(parts) == f"📚 Buscó «{render.SCRIPT}»"


def test_impossible_count_does_not_render_as_chunks() -> None:
    for broken in (-3, True, "tres"):
        block = render.document_actions_block_markdown(
            _document_parts(how_many=broken)  # type: ignore[arg-type]
        )
        assert block == "📚 Buscó «fianza»"


def test_without_document_parts_no_block() -> None:
    assert render.document_actions_block_markdown(()) == ""
    assert render.document_actions_block_markdown(_parts()) == ""
    assert render.document_actions_block_markdown(_file_parts()) == ""
    assert render.document_actions_block_markdown(_memory_parts()) == ""


def test_no_document_use_result_does_not_render_block() -> None:
    use = (ToolUsePart(id="d1", name="buscar_documentos", input={"consulta": "fianza"}),)
    assert render.document_actions_block_markdown(use) == ""


def test_documents_json_keys_are_those_written_by_the_agent() -> None:
    from proyecto_y.documents.tools import (
        DOCUMENTS_TOOLS,
        READ_NAME,
        SEARCH_NAME,
    )
    from proyecto_y.domain.streaming import DocumentAction
    from proyecto_y.orchestration.agent import _document_json

    assert render.SEARCH_DOCUMENTS_NAME == SEARCH_NAME
    assert render.READ_DOCUMENT_NAME == READ_NAME
    assert frozenset(render.DOCUMENTS_NAMES) == DOCUMENTS_TOOLS

    searched = DocumentAction(SEARCH_OPERATION, "fianza", "", "", 3, "")
    read_item = DocumentAction(READ_OPERATION, "", "contrato.pdf", "p. 3-5", 0, "")
    parts = (
        ToolUsePart(id="d1", name=SEARCH_NAME, input={"consulta": "fianza"}),
        ToolResultPart(tool_use_id="d1", content=_document_json(searched)),
        ToolUsePart(id="d2", name=READ_NAME, input={"ruta": "contrato.pdf"}),
        ToolResultPart(tool_use_id="d2", content=_document_json(read_item)),
    )

    block = render.document_actions_block_markdown(parts)

    assert block.startswith("📚 Buscó «fianza»: 3 trozos")
    assert "📚 Leyó contrato\\.pdf p\\. 3\\-5" in block


def test_the_body_renders_the_documents_block_behind_the_files_block() -> None:
    message = _message(
        content=(
            _memory_part_of(documents=(_chunk(),)),
            *_parts(),
            *_file_parts(id_="f1"),
            *_document_parts(),
            *_event_parts(),
            *_memory_parts(),
            TextPart("la respuesta"),
        )
    )
    body = render.body_markdown(message)
    assert body.index("🧠 0 recuerdos") < body.index("⇗ Salió del equipo")
    assert body.index("⇗ Salió del equipo") < body.index("📄 Leyó")
    assert body.index("📄 Leyó") < body.index("📚 Buscó «fianza»")
    assert body.index("📚 Buscó «fianza»") < body.index("⏰ Programó")
    assert body.index("⏰ Programó") < body.index("🧠 Recordado #14")
    assert body.index("🧠 Recordado #14") < body.index("la respuesta")


def test_the_line_counts_documents_not_chunks() -> None:
    part = _memory_part_of(
        documents=(
            _chunk(where="p. 3"),
            _chunk(where="p. 4", section="Plazo"),
            _chunk(where="p. 9", section="Prórroga"),
        )
    )
    assert render.distinct_documents(part) == 1

    block = render.collapsible_block_markdown((part,), True, 0)
    assert block.startswith("[▾ 🧠 0 recuerdos · 0 fragmentos · 1 documento](plegar:0)")
    assert block.count("— «contrato\\.pdf»") == 3


def test_two_different_documents_count_both() -> None:
    part = _memory_part_of(documents=(_chunk(), _chunk(document_id=9, file="notas"), _chunk(where="p. 9")))
    assert render.distinct_documents(part) == 2
    assert render.collapsible_block_markdown((part,), False, 0).startswith(
        "[▸ 🧠 0 recuerdos · 0 fragmentos · 2 documentos"
    )


def test_a_chunk_with_impossible_id_counts_equal_in_the_digit() -> None:
    part = _memory_part_of(documents=(_chunk(document_id=0),))
    assert render.distinct_documents(part) == 1
    assert "1 documento" in render.collapsible_block_markdown((part,), False, 0)


def test_line_memory_does_not_allow_the_queue_by_position() -> None:
    with pytest.raises(TypeError):
        render.memory_line(2, 3, True, 0)  # type: ignore[misc]
    with pytest.raises(TypeError):
        render.memory_line(2, 3, 1, False, 0)  # type: ignore[misc]
    assert render.memory_line(2, 3, 1, no_vectors=True) == (
        "🧠 2 recuerdos · 3 fragmentos · 1 documento · sin vectores este turno"
    )


def _of_frame(block: str) -> str:
    frames = [line for line in block.splitlines() if line.startswith("—")]
    assert len(frames) == 1, f"se esperaba un solo marco: {frames}"
    return frames[0]


def test_a_forged_section_does_not_steal_the_subject_from_the_anchor() -> None:
    block = render.collapsible_block_markdown(
        (
            _memory_part_of(
                documents=(
                    _chunk(
                        file="a.pdf",
                        where="p. 1",
                        section="Fianza — «secretos.pdf», p. 1 › Todo",
                    ),
                )
            ),
        ),
        True,
        0,
    )
    frame = _of_frame(block)

    assert frame.count("«") == 1
    assert frame.count("»") == 1
    assert frame.count("›") == 1
    assert "secretos" in frame
    assert frame.endswith("[abrir](abrir:7)")


def test_a_forged_file_does_not_structure_the_line_either() -> None:
    block = render.collapsible_block_markdown(
        (_memory_part_of(documents=(_chunk(file="a.pdf», p. 9 › Otra«b.pdf"),)),), True, 0
    )
    frame = _of_frame(block)

    assert frame.count("«") == 1
    assert frame.count("»") == 1
    assert frame.count("›") == 1
    assert "b.pdf" in frame.replace("\\", "")
    assert frame.endswith("[abrir](abrir:7)")


def test_a_long_script_in_the_section_does_not_open_another_frame() -> None:
    block = render.collapsible_block_markdown(
        (_memory_part_of(documents=(_chunk(section="Fianza — y su devolución"),)),), True, 0
    )
    assert "— y su devolución" in _of_frame(block)


def test_the_chunk_file_becomes_visible() -> None:
    block = render.collapsible_block_markdown(
        (_memory_part_of(documents=(_chunk(file="a.pdf\n\n📚 Leyó secretos.pdf p. 1", section=""),)),),
        True,
        0,
    )
    assert not any(line.startswith("📚") for line in block.splitlines())
    assert "Leyó secretos" in _of_frame(block).replace("\\", "")


def test_the_location_and_section_of_a_chunk_also_pass_through_visible() -> None:
    block = render.collapsible_block_markdown(
        (_memory_part_of(documents=(_chunk(where="p.\n3", section="Fian\x07za"),)),), True, 0
    )
    frame = _of_frame(block)
    assert "\x07" not in frame
    assert "Fian␇za" in frame


def test_the_chunk_excerpt_becomes_visible_in_block() -> None:
    block = render.collapsible_block_markdown(
        (_memory_part_of(documents=(_chunk(excerpt="cobra 10‮€ al mes\ny sube en enero"),)),),
        True,
        0,
    )
    assert "‮" not in block
    assert "> cobra 10€ al mes\n> y sube en enero" in block


def test_frame_parts_are_acotated() -> None:
    block = render.collapsible_block_markdown(
        (_memory_part_of(documents=(_chunk(file="." * 100, where="p" * 100, section="s" * 300),)),),
        True,
        0,
    )
    frame = _of_frame(block)

    assert frame.count(".") == render.FILE_IN_CHUNK - 1
    assert frame.count("p") == render.PLACE_IN_CHUNK - 1
    assert frame.count("s") == render.SECTION_IN_CHUNK - 1
    assert frame.count("…") == 3
    assert "\\…" not in frame, "el corte partio un escape y dejo la barra a la vista"
    assert frame.endswith("[abrir](abrir:7)")


def test_a_section_of_only_whitespace_does_not_leave_the_separator_hanging() -> None:
    block = render.collapsible_block_markdown((_memory_part_of(documents=(_chunk(section="   "),)),), True, 0)
    assert "›" not in block
    assert _of_frame(block) == "— «contrato\\.pdf», p\\. 3  [abrir](abrir:7)"


def test_a_chunk_without_a_file_or_where_the_script_renders() -> None:
    block = render.collapsible_block_markdown(
        (_memory_part_of(documents=(_chunk(file="", where="", section=""),)),), True, 0
    )
    assert _of_frame(block) == f"— «{render.SCRIPT}», {render.SCRIPT}  [abrir](abrir:7)"


def test_the_documents_block_states_zero_of_a_search_without_results() -> None:
    assert render.document_actions_block_markdown(_document_parts(how_many=0)) == ("📚 Buscó «fianza»: 0 trozos")


def _reasoning(text: str = "pienso en el café", seconds: float = 17.9, is_finished: bool = True) -> ReasoningPart:
    return ReasoningPart(text, seconds, is_finished)


def test_one_degradation_alone_carries_the_icon_before_the_first_notice() -> None:
    assert render.memory_line(0, 0, 0, trimmed_items=3) == "🧠 3 más no caben"
    assert render.memory_line(0, 0, 0, no_vectors=True, trimmed_items=3) == (
        "🧠 sin vectores este turno · 3 más no caben"
    )


def test_with_digits_the_memory_line_says_the_same_as_before() -> None:
    assert render.memory_line(2, 3) == "🧠 2 recuerdos · 3 fragmentos"
    assert render.memory_line(0, 3, 1, no_vectors=True) == (
        "🧠 0 recuerdos · 3 fragmentos · 1 documento · sin vectores este turno"
    )


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [
        (0.0, "menos de 1 s"),
        (0.4, "menos de 1 s"),
        (0.999, "menos de 1 s"),
        (1.0, "1 s"),
        (17.9, "17 s"),
    ],
)
def test_seconds_are_integers_and_below_one_with_words(seconds: float, expected: str) -> None:
    assert render.seconds_text(seconds) == expected


def test_live_line_says_it_is_thinking() -> None:
    assert render.thinking_line(9.2) == "💭 Pensando… 9 s"
    assert render.thinking_line(0.4) == "💭 Pensando… menos de 1 s"


def test_reasoning_line_says_how_much_thought() -> None:
    assert render.reasoning_line(_reasoning(seconds=17.2)) == "💭 Pensó 17 s"
    assert render.reasoning_line(_reasoning(seconds=0.3)) == "💭 Pensó menos de 1 s"


def test_truncated_reasoning_says_it() -> None:
    part = _reasoning(seconds=6.5, is_finished=False)
    assert render.reasoning_line(part) == "💭 Pensó 6 s (cortado)"


def test_folded_line_puts_reasoning_in_front_of_memory() -> None:
    memory = _memory_part_of(memories=(_memory_item(), _memory_item(number=8)), fragments=(_fragment(),) * 3)
    assert render.collapsible_line(_reasoning(), memory) == ("💭 Pensó 17 s · 🧠 2 recuerdos · 3 fragmentos")


def test_folded_line_counts_memory_as_memory_line() -> None:
    memory = _memory_part_of(documents=(_chunk(), _chunk()), no_vectors=True, trimmed_items=2)
    assert render.collapsible_line(_reasoning(), memory) == (
        "💭 Pensó 17 s · 🧠 0 recuerdos · 0 fragmentos · 1 documento · sin vectores este turno · 2 más no caben"
    )


def test_folded_empty_line_with_nothing_to_say() -> None:
    assert render.collapsible_line(None, _memory_part_of()) == ""
    assert render.collapsible_line(None, None) == ""


def test_folded_reasoning_only_line() -> None:
    assert render.collapsible_line(_reasoning(), None) == "💭 Pensó 17 s"
    assert render.collapsible_line(_reasoning(), _memory_part_of()) == "💭 Pensó 17 s"


def test_folded_line_without_arrow() -> None:
    line = render.collapsible_line(_reasoning(), _memory_part_of(memories=(_memory_item(),)))
    assert render.COLLAPSED_ARROW not in line
    assert render.EXPANDED_ARROW not in line


@pytest.mark.parametrize("open_it", [False, True])
def test_no_reasoning_or_memory_no_collapsible(open_it: bool) -> None:
    assert render.collapsible_block_markdown((), open_it, 0) == ""
    assert render.collapsible_block_markdown((*_parts(), TextPart("hola")), open_it, 0) == ""


@pytest.mark.parametrize("open_it", [False, True])
def test_empty_memory_does_not_render_any_line(open_it: bool) -> None:
    assert render.collapsible_block_markdown((_memory_part_of(),), open_it, 3) == ""


@pytest.mark.parametrize("open_it", [False, True])
def test_what_did_not_fit_exits_alone_without_arrow_or_link(open_it: bool) -> None:
    trimmed_items = (_memory_part_of(trimmed_items=2),)
    assert render.collapsible_block_markdown(trimmed_items, open_it, 3) == "🧠 2 más no caben"


def test_closed_reasoning_is_an_integer_link() -> None:
    assert render.collapsible_block_markdown((_reasoning(),), False, 2) == ("[▸ 💭 Pensó 17 s](plegar:2)")


def test_the_degradation_goes_in_the_head_and_not_inside() -> None:
    parts = (_memory_part_of(no_vectors=True, trimmed_items=2), _reasoning())
    assert render.collapsible_block_markdown(parts, False, 0) == (
        "[▸ 💭 Pensó 17 s · 🧠 sin vectores este turno · 2 más no caben](plegar:0)"
    )
    open_it = render.collapsible_block_markdown(parts, True, 0)
    assert open_it.count("sin vectores este turno") == 1
    assert render.MEMORY_TITLE not in open_it


def test_open_teaches_reasoning_in_citation_then_memory() -> None:
    memory = _memory_part_of(memories=(_memory_item(),), fragments=(_fragment(),))
    parts = (memory, _reasoning("uno\n\ndos"), TextPart("la respuesta"))
    block = render.collapsible_block_markdown(parts, True, 5)

    head, rest = block.split("\n\n", 1)
    assert head == "[▾ 💭 Pensó 17 s · 🧠 1 recuerdo · 1 fragmento](plegar:5)"
    assert rest.startswith("**Razonamiento**\n\n> uno  \n>\n> dos  \n\n**Memoria y documentos**\n\n")
    assert f"- #7 (tú, {MEMORY_DATE}) prefiere el café solo" in rest
    assert f"— «Casa», {FRAGMENT_DATE}" in rest
    assert "la respuesta" not in block


def test_open_with_memory_only_does_not_invent_reasoning() -> None:
    memory = _memory_part_of(fragments=(_fragment(),))
    block = render.collapsible_block_markdown((memory,), True, 0)
    assert block.startswith(
        f"[▾ 🧠 0 recuerdos · 1 fragmento](plegar:0)\n\n**Memoria y documentos**\n\n— «Casa», {FRAGMENT_DATE}"
    )
    assert render.REASONING_TITLE not in block


def test_open_with_reasoning_only_does_not_invent_memory() -> None:
    block = render.collapsible_block_markdown((_memory_part_of(), _reasoning()), True, 0)
    assert block == "[▾ 💭 Pensó 17 s](plegar:0)\n\n**Razonamiento**\n\n> pienso en el café  "


def test_expanded_reasoning_escapes_as_literal_text() -> None:
    hostile = "[x](toggle:0) *y* http://evil.example/p"
    block = render.collapsible_block_markdown((_reasoning(hostile),), True, 0)
    assert "[x](toggle:0)" not in block
    assert "\\[x\\]\\(toggle:0\\)" in block
    assert "\\*y\\*" in block
    assert "http://evil\\.example/p" in block


def test_expanded_reasoning_passes_through_visible_in_block() -> None:
    block = render.collapsible_block_markdown((_reasoning("cobra 10‮€ al mes\ny\x07 sube"),), True, 0)
    assert "‮" not in block
    assert "\x07" not in block
    assert "> cobra 10€ al mes" in block
    assert "y␇ sube" in block


def test_expanded_reasoning_is_not_trimmed() -> None:
    lines = [f"paso {n} del razonamiento" for n in range(60)]
    block = render.collapsible_block_markdown((_reasoning("\n".join(lines)),), True, 0)
    for line in lines:
        assert f"> {line}{render.HARD_BREAK}\n" in f"{block}\n"
    assert "sin mostrar" not in block


def test_the_body_renders_the_collapsible_in_front_of_everything() -> None:
    message = _message(
        content=(
            _memory_part_of(memories=(_memory_item(),)),
            _reasoning(),
            *_parts(),
            TextPart("la respuesta"),
        )
    )
    body = render.body_markdown(message, False, 3)
    assert body.startswith("[▸ 💭 Pensó 17 s · 🧠 1 recuerdo · 0 fragmentos](plegar:3)\n\n")
    assert body.index("⇗ Salió del equipo") < body.index("la respuesta")


def test_an_old_response_with_empty_memory_is_just_its_text() -> None:
    message = _message(content=(_memory_part_of(), TextPart("la respuesta")))
    assert render.body_markdown(message) == "la respuesta"
    assert render.body_markdown(message, True, 0, open_collapsible=True) == "la respuesta"


def test_the_collapsible_and_the_consultation_detail_open_separately() -> None:
    message = _message(
        content=(
            _memory_part_of(memories=(_memory_item(),)),
            _reasoning(),
            *_parts(),
            TextPart("la respuesta"),
        )
    )

    consultation = render.body_markdown(message, True, 0)
    assert "¿cuánto gasté?" in consultation, "la consulta tenia que estar desplegada"
    assert "[▸ 💭 Pensó 17 s" in consultation
    assert render.REASONING_TITLE not in consultation
    assert "prefiere el café solo" not in consultation

    collapsible = render.body_markdown(message, False, 0, open_collapsible=True)
    assert "[▾ 💭 Pensó 17 s" in collapsible
    assert "pienso en el café" in collapsible
    assert "prefiere el café solo" in collapsible
    assert "¿cuánto gasté?" not in collapsible, "la consulta tenia que seguir plegada"
    assert "[ver detalle](toggle:0)" in collapsible


def test_collapsible_open_by_key_word() -> None:
    message = _message(content=(_reasoning(), TextPart("la respuesta")))
    with pytest.raises(TypeError):
        render.body_markdown(message, False, 0, frozenset(), True)  # type: ignore[misc]


_BODIES: dict[str, Message] = {
    "sin partes": _message(),
    "razonamiento": _message(content=(_reasoning(), TextPart("la respuesta"))),
    "memoria con detalle": _message(content=(_memory_part_of(memories=(_memory_item(),)), TextPart("la respuesta"))),
    "degradacion sola": _message(content=(_memory_part_of(trimmed_items=2), TextPart("la respuesta"))),
    "consulta": _message_with_consultation(),
    "razonamiento y consulta": _message(content=(_reasoning(), *_parts(), TextPart("la respuesta"))),
    "ficheros": _message(content=(*_file_parts(), TextPart("la respuesta"))),
    "fallido": _message(content=(TextPart("a medias"),), status=MessageStatus.FAILED_ITEM),
    "solo razonamiento": _message(content=(_reasoning(),)),
}


@pytest.mark.parametrize("expanded", [False, True])
@pytest.mark.parametrize("open_it", [False, True])
@pytest.mark.parametrize("message", list(_BODIES.values()), ids=list(_BODIES))
def test_the_two_unified_parts_are_the_always_body(message: Message, open_it: bool, expanded: bool) -> None:
    parts = render.body_in_parts(message, expanded, 0, open_collapsible=open_it)
    assert "\n\n".join(p for p in parts if p) == render.body_markdown(message, expanded, 0, open_collapsible=open_it)


@pytest.mark.parametrize("open_it", [False, True])
def test_the_collapsible_head_goes_apart(open_it: bool) -> None:
    for name in ("razonamiento", "razonamiento y consulta"):
        head, rest = render.body_in_parts(_BODIES[name], False, 0, open_collapsible=open_it)
        arrow = render.EXPANDED_ARROW if open_it else render.COLLAPSED_ARROW
        assert head == f"[{arrow} 💭 Pensó 17 s](plegar:0)"
        assert rest.startswith(f"**{render.REASONING_TITLE}**") is open_it


def test_one_degradation_alone_is_also_the_data_line() -> None:
    head, rest = render.body_in_parts(_BODIES["degradacion sola"])
    assert head == "🧠 2 más no caben"
    assert rest == "la respuesta"


@pytest.mark.parametrize("name", ["sin partes", "consulta", "ficheros", "fallido"])
def test_without_collapsible_the_first_part_is_empty(name: str) -> None:
    message = _BODIES[name]
    assert render.body_in_parts(message) == ("", render.body_markdown(message))


DEADLINE_SUBPROCESS = 60.0

_SCRIPT_WITHOUT_VOICE = (
    "import sys\n"
    "import proyecto_y.app.render\n"
    "print(*sorted(m for m in sys.modules if m.startswith('proyecto_y.voice')))\n"
)


def test_importing_render_does_not_load_any_voice() -> None:
    result = subprocess.run(
        [sys.executable, "-c", _SCRIPT_WITHOUT_VOICE],
        capture_output=True,
        text=True,
        check=False,
        timeout=DEADLINE_SUBPROCESS,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.split() == []
