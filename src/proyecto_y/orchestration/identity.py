"""Las instrucciones fijas del asistente."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

from proyecto_y.config.assistant import AssistantConfig
from proyecto_y.domain.messages import Message, Role, TextPart
from proyecto_y.providers.base import ModelProvider

MAX_PROVIDERS_IN_PROMPT = 6


def _providers_list(providers: Sequence[tuple[str, bool]]) -> str:
    if not providers:
        return ""
    names = [f"{identifier} (remoto)" if remote else identifier for identifier, remote in providers]
    if len(names) <= MAX_PROVIDERS_IN_PROMPT:
        return ", ".join(names)
    rest = len(names) - MAX_PROVIDERS_IN_PROMPT
    return ", ".join(names[:MAX_PROVIDERS_IN_PROMPT]) + f" y {rest} más"


def local_message(
    config: AssistantConfig,
    providers: Sequence[tuple[str, bool]],
    *,
    has_consultation: bool,
    now: datetime | None = None,
    memory_block: str = "",
) -> Message:
    moment = now or datetime.now(UTC)
    date = moment.astimezone().strftime("%d/%m/%Y")
    names = _providers_list(providers)
    tone = f" Tono: {config.tone}." if config.tone else ""
    inventory = f"Por si te preguntan: los proveedores configurados son {names}. " if names else ""
    consultation = (
        " Si el usuario pide consultar a un modelo mayor, la aplicación lo hace por ti.\n" if has_consultation else "\n"
    )
    memory = f"\n{memory_block}\n" if memory_block else " "
    text = (
        f"Eres {config.name}, un asistente que se ejecuta en el ordenador del "
        f"usuario.{tone} Respondes con tus propios conocimientos.\n"
        f"{inventory}"
        "El usuario decide qué modelo atiende cada mensaje y si algo sale del "
        "equipo; antes de salir, la aplicación puede pedirle confirmación. Eso "
        f"ocurre fuera de ti.{consultation}"
        "No sabes más detalles de la aplicación, y no menciones nada de esto "
        f"salvo que te pregunten.{memory}Fecha de hoy: "
        f"{date}"
    )
    return Message(role=Role.SYSTEM, content=(TextPart(text),), created_at=moment)


def remote_message(config: AssistantConfig) -> Message:
    tone = f" Tono: {config.tone}." if config.tone else ""
    text = f"Eres {config.name}.{tone} Responde de forma directa, en el idioma de la pregunta."
    return Message(role=Role.SYSTEM, content=(TextPart(text),), created_at=datetime.now(UTC))


@dataclass(frozen=True, slots=True)
class Identity:
    config: AssistantConfig
    providers: tuple[tuple[str, bool], ...]
    has_consultation: bool

    def for_(self, provider: ModelProvider, block: str = "") -> Message:
        if provider.is_remote:
            return remote_message(self.config)
        return local_message(
            self.config,
            self.providers,
            has_consultation=self.has_consultation,
            memory_block=block,
        )
