from proyecto_y.state.kinds import Activity, Snapshot

LISTENING_ICON = "\U0001f3a4"
TRANSCRIBING_ICON = "\u270d"
THINKING_ICON = "\U0001f4ad"
CONSULTING_ICON = "\u21d7"
RESPONDING_ICON = "\u270e"
SPEAKING_ICON = "\U0001f50a"
WAITING_ICON = "\u23f3"
ERROR_ICON = "\u26a0"

_LINES = {
    Activity.IS_LISTENING: f"{LISTENING_ICON} Escuchando",
    Activity.TRANSCRIBING: f"{TRANSCRIBING_ICON} Transcribiendo…",
    Activity.THINKING: f"{THINKING_ICON} Pensando…",
    Activity.CONSULTING: CONSULTING_ICON + " Consultando a {detail}…",
    Activity.RESPONDING: f"{RESPONDING_ICON} Respondiendo…",
    Activity.SPEAKING: f"{SPEAKING_ICON} Hablando",
    Activity.AWAITING_CONFIRMATION: f"{WAITING_ICON} Esperando tu confirmación",
    Activity.ERROR: ERROR_ICON + " {detail}",
    Activity.IDLE: "",
}


def line_text_of(inst: Snapshot) -> str:
    return _LINES[inst.activity].replace("{detail}", inst.detail)


def tray_text(inst: Snapshot, name: str) -> str:
    line = line_text_of(inst)
    return f"{name} — {line}" if line else name
