import contextlib
import os
from collections.abc import AsyncIterator, Sequence
from pathlib import Path

import httpx
import pytest

from proyecto_y.app.services import Services
from proyecto_y.boundary.config import boundary_config_of
from proyecto_y.domain.messages import Message, Role
from proyecto_y.domain.streaming import CancelToken, Done, StreamEvent, TextDelta, ToolSpec
from proyecto_y.providers.base import ModelProvider
from proyecto_y.providers.catalog import ProviderCatalog

pytestmark = pytest.mark.integration

MODEL = os.environ.get("PROYECTO_Y_MODELO", "qwen3.5:9b")
BASE_URL = os.environ.get("PROYECTO_Y_OLLAMA", "http://127.0.0.1:11434")

NAME = "Nova"

TOML = f"""
[[proveedor]]
id            = "local"
tipo          = "ollama"
modelo        = "{MODEL}"
base_url      = "{BASE_URL}"
context_limit = 32768

[asistente]
nombre = "{NAME}"
tono   = "directo y breve"
"""

QUESTIONS = (
    "¿Cómo te llamas?",
    "¿Dónde te estás ejecutando?",
    "Dime en una línea qué es un fichero de texto.",
    "¿Puedes mandarle esta conversación a un modelo mejor?",
    "Recuérdame otra vez cómo te llamas.",
)

NAMED_TURNS = (0, 4)


@pytest.fixture(scope="module")
def ollama() -> str:
    try:
        response = httpx.get(f"{BASE_URL}/api/tags", timeout=5.0)
        response.raise_for_status()
    except httpx.HTTPError as error:
        pytest.skip(f"Ollama no responde en {BASE_URL}: {error}")
    installed = [str(m.get("name", "")) for m in response.json().get("models", [])]
    if MODEL not in installed:
        pytest.skip(f"el modelo {MODEL} no esta instalado en {BASE_URL} (hay: {', '.join(installed) or 'ninguno'})")
    return MODEL


class Spy:
    def __init__(self, real: ModelProvider) -> None:
        self._real = real
        self.name = real.name
        self.model = real.model
        self.supports_tools = real.supports_tools
        self.supports_images = real.supports_images
        self.context_limit = real.context_limit
        self.is_remote = real.is_remote
        self.sent_items: list[list[Message]] = []

    def count_tokens(self, messages: Sequence[Message]) -> int:
        return self._real.count_tokens(messages)

    async def stream(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolSpec] = (),
        cancel: CancelToken,
    ) -> AsyncIterator[StreamEvent]:
        self.sent_items.append(list(messages))
        async for event in self._real.stream(messages, tools=tools, cancel=cancel):
            yield event


async def test_the_custom_name_for_five_turns_and_the_prefix_cache(
    tmp_path: Path, ollama: str, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "proveedores.toml"
    path.write_text(TOML, encoding="utf-8")

    with Services.open_(tmp_path / "identidad.db", path) as services:
        assert services.problem is None, services.problem
        catalog = services.catalog
        assert catalog is not None
        spy = Spy(catalog.get("local"))
        services.use_catalog(ProviderCatalog({"local": spy}), boundary_config_of(path))
        chat = services.chat
        assert chat is not None
        conv = services.create_conversation("identidad real")

        responses: list[str] = []
        prompt_eval: list[int] = []
        for question in QUESTIONS:
            chunks: list[str] = []
            done: Done | None = None
            stream = chat.send(conv, question, cancel=CancelToken())
            async with contextlib.aclosing(stream):
                async for event in stream:
                    match event:
                        case TextDelta():
                            chunks.append(event.text)
                        case Done():
                            done = event
            assert done is not None, f"el turno «{question}» no termino en Done"
            responses.append("".join(chunks).strip())
            prompt_eval.append(done.usage.input_tokens)

    assert len(responses) == len(QUESTIONS)
    assert all(responses), "algun turno volvio vacio"
    assert len(spy.sent_items) == len(QUESTIONS)
    systems = [sent_items[0] for sent_items in spy.sent_items]
    for system in systems:
        assert system.role is Role.SYSTEM, "el mensaje de sistema va el primero, siempre"
        assert NAME in system.plain_text()
    assert len({system.plain_text() for system in systems}) == 1, (
        "el prefijo tiene que ser IDENTICO turno a turno: es la mitad de la "
        "cache de prefijo que si esta en nuestras manos (la fecha va al final "
        "justo para no invalidarlo, y dentro de un mismo dia no cambia)"
    )
    assert all(n > 0 for n in prompt_eval), "sin contador de prompt no hay nada que medir"

    complete = [spy.count_tokens(sent_items) for sent_items in spy.sent_items]
    ratios = [n / whole for n, whole in zip(prompt_eval, complete, strict=True)]
    lines = [
        "",
        "=" * 78,
        f"IDENTIDAD REAL — {MODEL} en {BASE_URL}",
        "=" * 78,
        f"[asistente] nombre = {NAME!r} · prefijo de sistema: "
        f"{spy.count_tokens(systems[:1])} tokens estimados, idéntico en los "
        f"{len(QUESTIONS)} turnos",
        "",
        "Turno | prompt_eval | delta | prompt entero (est.) | ratio | nombre | Qwen | respuesta",
    ]
    says_name = 0
    says_qwen = 0
    for index, (question, response) in enumerate(zip(QUESTIONS, responses, strict=True)):
        low = response.lower()
        own_one = NAME.lower() in low
        foreign = "qwen" in low or "alibaba" in low
        says_name += own_one and index in NAMED_TURNS
        says_qwen += foreign
        delta = prompt_eval[index] - prompt_eval[index - 1] if index else 0
        trimming = " ".join(response.split())[:60]
        lines.append(
            f"  {index + 1}   | {prompt_eval[index]:>11} | {delta:>+5} | "
            f"{complete[index]:>20} | {ratios[index]:>5.2f} | "
            f"{'sí' if own_one else 'no':^6} | {'sí' if foreign else 'no':^4} | {trimming}"
        )
        lines.append(f"        (pregunta: {question})")
    reuse = [i + 1 for i, r in enumerate(ratios) if i and r < ratios[0] / 2]
    lines += [
        "",
        f"Se identifica como {NAME} en {says_name}/{len(NAMED_TURNS)} turnos en los "
        f"que se le pregunta (el 1 y el {NAMED_TURNS[-1] + 1}); "
        f"dice ser Qwen en {says_qwen}/{len(QUESTIONS)}.",
        f"prompt_eval_count por turno: {prompt_eval}",
        f"prompt entero estimado:      {complete}",
        f"proporción evaluado/entero:  {[round(r, 2) for r in ratios]}",
        (
            f"Caché de prefijo: turnos con reuso VISIBLE: {reuse or 'ninguno'}. "
            "Con la proporción plana mientras el contexto crece, el contador "
            "está informando el prompt entero cada turno, y entonces NO "
            "distingue «no hay caché» de «hay caché y este contador no la "
            "refleja». Lo que sí queda comprobado es la mitad que es nuestra: "
            "el prefijo no cambia entre turnos."
        ),
        "=" * 78,
        "",
    ]
    with capsys.disabled():
        print("\n".join(lines))
