import threading
from collections.abc import Callable

from PySide6.QtCore import QObject, Signal

from proyecto_y.state import ConfirmationKey, Snapshot, StateController

NOTICES_LIMIT = 100


class StateCoordinator(QObject):
    changed = Signal(object)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._controller = StateController()
        self._notified = self._controller.current
        self._notifying = False
        self._thread = threading.get_ident()

    def _notify(self) -> Snapshot:
        if self._notifying:
            return self.current
        self._notifying = True
        try:
            rounds = 0
            while (inst := self._controller.current) != self._notified:
                rounds += 1
                if rounds > NOTICES_LIMIT:
                    raise RuntimeError(
                        f"el estado no se asienta tras {NOTICES_LIMIT} avisos: un slot"
                        " de `cambiado` lo cambia en cada aviso"
                    )
                self._notified = inst
                self.changed.emit(inst)
        finally:
            self._notifying = False
        return self.current

    def _count(self, done: Callable[[StateController], object]) -> Snapshot:
        if threading.get_ident() != self._thread:
            raise RuntimeError(
                "StateCoordinator solo se usa desde el hilo que lo creo (el de la"
                " interfaz): cuenta los hechos desde un slot, no desde el hilo motor"
            )
        done(self._controller)
        return self._notify()

    def listening(self, active: bool) -> Snapshot:
        return self._count(lambda c: c.listening(active))

    def transcription(self, active: bool) -> Snapshot:
        return self._count(lambda c: c.transcription(active))

    def turn(self, active: bool) -> Snapshot:
        return self._count(lambda c: c.turn(active))

    def failed_turn(self) -> Snapshot:
        return self._count(lambda c: c.failed_turn())

    def reasoning(self, active: bool) -> Snapshot:
        return self._count(lambda c: c.reasoning(active))

    def consultation(self, destination: str | None) -> Snapshot:
        return self._count(lambda c: c.consultation(destination))

    def voice(self, sounding: bool) -> Snapshot:
        return self._count(lambda c: c.voice(sounding))

    def confirmation(self, key: ConfirmationKey, pending: bool) -> Snapshot:
        return self._count(lambda c: c.confirmation(key, pending))

    def voice_failed(self) -> Snapshot:
        return self._count(lambda c: c.voice_failed())

    def conversation_changed(self) -> Snapshot:
        return self._count(lambda c: c.conversation_changed())

    @property
    def current(self) -> Snapshot:
        return self._controller.current
