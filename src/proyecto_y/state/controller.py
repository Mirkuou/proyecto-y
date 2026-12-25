"""Calcula qué está haciendo el asistente."""

from proyecto_y.state.kinds import PRIORITY, Activity, ConfirmationKey, Snapshot

TURN_ERROR = "No se pudo responder"
VOICE_ERROR_TEXT = "Falló la voz"


class StateController:
    def __init__(self) -> None:
        self._listening = False
        self._transcriptions = 0
        self._turn = False
        self._reasoning = False
        self._voice = False
        self._consultation: str | None = None
        self._confirmations: set[ConfirmationKey] = set()
        self._error: str | None = None

    def _begins(self) -> None:
        self._error = None

    def listening(self, active: bool) -> Snapshot:
        if active and not self._listening:
            self._begins()
        self._listening = active
        return self.current

    def transcription(self, active: bool) -> Snapshot:
        if active:
            if not self._transcriptions:
                self._begins()
            self._transcriptions += 1
        else:
            self._transcriptions = max(0, self._transcriptions - 1)
        return self.current

    def turn(self, active: bool) -> Snapshot:
        if active:
            if not self._turn:
                self._begins()
        else:
            self._reasoning = False
            self._consultation = None
        self._turn = active
        return self.current

    def failed_turn(self) -> Snapshot:
        self.turn(False)
        self._error = TURN_ERROR
        return self.current

    def reasoning(self, active: bool) -> Snapshot:
        if active and not self._reasoning:
            self._begins()
        self._reasoning = active
        return self.current

    def consultation(self, destination: str | None) -> Snapshot:
        if destination is not None and self._consultation is None:
            self._begins()
        self._consultation = destination
        return self.current

    def voice(self, sounding: bool) -> Snapshot:
        if sounding and not self._voice:
            self._begins()
        self._voice = sounding
        return self.current

    def confirmation(self, key: ConfirmationKey, pending: bool) -> Snapshot:
        if pending:
            if key not in self._confirmations:
                self._begins()
            self._confirmations.add(key)
        else:
            self._confirmations.discard(key)
        return self.current

    def voice_failed(self) -> Snapshot:
        self._error = VOICE_ERROR_TEXT
        return self.current

    def conversation_changed(self) -> Snapshot:
        self._error = None
        return self.current

    @property
    def current(self) -> Snapshot:
        active_items = {
            Activity.AWAITING_CONFIRMATION: bool(self._confirmations),
            Activity.IS_LISTENING: self._listening,
            Activity.SPEAKING: self._voice,
            Activity.CONSULTING: self._consultation is not None,
            Activity.THINKING: self._reasoning,
            Activity.TRANSCRIBING: self._transcriptions > 0,
            Activity.RESPONDING: self._turn,
            Activity.ERROR: self._error is not None,
            Activity.IDLE: True,
        }
        details = {
            Activity.CONSULTING: self._consultation or "",
            Activity.ERROR: self._error or "",
        }
        activity = next(a for a in PRIORITY if active_items[a])
        return Snapshot(activity, details.get(activity, ""))
