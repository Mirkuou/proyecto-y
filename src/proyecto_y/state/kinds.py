from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

ConfirmationKey = Literal["frontera", "permiso", "permiso_mcp"]


class Activity(StrEnum):
    IDLE = "reposo"
    ERROR = "error"
    RESPONDING = "respondiendo"
    TRANSCRIBING = "transcribiendo"
    THINKING = "pensando"
    CONSULTING = "consultando"
    SPEAKING = "hablando"
    IS_LISTENING = "escuchando"
    AWAITING_CONFIRMATION = "esperando_confirmacion"


PRIORITY: tuple[Activity, ...] = (
    Activity.AWAITING_CONFIRMATION,
    Activity.IS_LISTENING,
    Activity.SPEAKING,
    Activity.CONSULTING,
    Activity.THINKING,
    Activity.TRANSCRIBING,
    Activity.RESPONDING,
    Activity.ERROR,
    Activity.IDLE,
)


@dataclass(frozen=True, slots=True)
class Snapshot:
    activity: Activity
    detail: str = ""
