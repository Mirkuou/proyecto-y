"""Segunda revisión: el modelo local juzga si algo es sensible."""

from dataclasses import dataclass
from datetime import UTC, datetime

from proyecto_y.boundary import patterns
from proyecto_y.domain.messages import Message, Role, TextPart
from proyecto_y.domain.streaming import CancelToken, Failed, TextDelta
from proyecto_y.providers.base import ModelProvider

CLASSIFIER_PROMPT = """Eres un filtro de privacidad. Vas a leer UN mensaje de una conversacion.
Di si contiene datos personales o sensibles que no deberian salir de este
ordenador sin permiso: nombres y apellidos reales, direcciones postales,
telefonos, correos, credenciales o claves, datos medicos, datos financieros.

Responde EXACTAMENTE con una de estas dos formas y nada mas:
SI: <motivo en pocas palabras>
NO

{hints}Mensaje:
---
{text}
---"""


@dataclass(frozen=True, slots=True)
class Verdict:
    marking: bool
    reason: str = ""


class LocalClassifier:
    def __init__(self, provider: ModelProvider) -> None:
        self._provider = provider
        self._cache: dict[tuple[str, str], Verdict] = {}

    async def classify(self, message: Message, cancel: CancelToken | None = None) -> Verdict | None:
        text = message.plain_text()
        key = (str(message.role), text)
        in_cache = self._cache.get(key)
        if in_cache is not None:
            return in_cache

        notice = "".join(f"PISTA: el texto parece contener un {hint}.\n" for hint in patterns.hints(text))
        prompt = CLASSIFIER_PROMPT.format(hints=notice and notice + "\n", text=text)
        http_request = [Message(role=Role.USER, content=(TextPart(prompt),), created_at=datetime.now(UTC))]

        chunks: list[str] = []
        try:
            async for event in self._provider.stream(http_request, cancel=cancel or CancelToken()):
                match event:
                    case TextDelta():
                        chunks.append(event.text)
                    case Failed():
                        return None
        except Exception:
            return None

        verdict = _interpret("".join(chunks))
        if verdict is not None:
            self._cache[key] = verdict
        return verdict


_ORNAMENTS = " \t.,:;!*_"


def _clean_text(fragment: str) -> str:
    return fragment.strip(_ORNAMENTS)


def _interpret(response: str) -> Verdict | None:
    flat = response.strip()
    if not flat:
        return None
    first_line = flat.splitlines()[0]

    if _clean_text(first_line).upper() == "NO":
        return Verdict(False)

    tokens = first_line.split()
    raw_first_token = tokens[0] if tokens else ""
    first_token = _clean_text(raw_first_token).upper()
    if first_token.startswith(("SI", "SÍ")):
        if ":" in flat:
            _, _, rest = flat.partition(":")
            lines = rest.strip().splitlines()
            reason = lines[0][:120] if lines else ""
        else:
            rest = first_line[len(raw_first_token) :]
            reason = _clean_text(rest)[:120]
        return Verdict(True, reason=reason)

    return None
