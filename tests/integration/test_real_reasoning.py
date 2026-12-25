import asyncio
import os
import time
from datetime import UTC, datetime

import httpx
import pytest

from proyecto_y.domain.messages import Message, Role, TextPart
from proyecto_y.domain.streaming import (
    CancelToken,
    Done,
    Failed,
    ReasoningDelta,
    StreamEvent,
    TextDelta,
)
from proyecto_y.providers.ollama import OllamaProvider

pytestmark = pytest.mark.integration

BASE_URL = "http://127.0.0.1:11434"
MODEL = os.environ.get("PROYECTO_Y_MODELO_RAZONAR", "qwen3.5:2b")
DEADLINE = 120.0


@pytest.fixture(scope="module")
def model() -> str:
    try:
        response = httpx.get(f"{BASE_URL}/api/tags", timeout=5.0)
        response.raise_for_status()
    except httpx.HTTPError as error:
        pytest.skip(f"Ollama no responde en {BASE_URL}: {error}")
    installed = [str(m.get("name", "")) for m in response.json().get("models", [])]
    if MODEL not in installed:
        pytest.skip(f"el modelo {MODEL} no esta instalado en {BASE_URL} (hay: {', '.join(installed) or 'ninguno'})")
    return MODEL


@pytest.mark.timeout(DEADLINE + 30)
async def test_the_model_reasons_before_answering(model: str, capsys: pytest.CaptureFixture[str]) -> None:
    async with httpx.AsyncClient(timeout=httpx.Timeout(DEADLINE, connect=10.0)) as client:
        provider = OllamaProvider(model=model, base_url=BASE_URL, client=client)
        assert await provider.can_reason() is True

        question = Message(
            role=Role.USER,
            content=(TextPart("¿Cuánto es 2 + 3? Di solo el número."),),
            created_at=datetime.now(UTC),
        )
        events: list[tuple[float, StreamEvent]] = []
        beginning = time.monotonic()

        async def consume() -> None:
            async for event in provider.stream([question], cancel=CancelToken(), think=True):
                events.append((time.monotonic() - beginning, event))

        await asyncio.wait_for(consume(), DEADLINE)

    failures = [e for _, e in events if isinstance(e, Failed)]
    assert failures == []
    assert isinstance(events[-1][1], Done)
    with_content = [(t, e) for t, e in events if isinstance(e, ReasoningDelta | TextDelta) and e.text]
    assert with_content, "el modelo no dijo nada"
    assert isinstance(with_content[0][1], ReasoningDelta), "lo primero es el razonamiento"
    first_text = next(i for i, (_, e) in enumerate(events) if isinstance(e, TextDelta))
    first_reasoning = next(i for i, (_, e) in enumerate(events) if isinstance(e, ReasoningDelta))
    assert first_reasoning < first_text
    texts = [t for t, e in with_content if isinstance(e, TextDelta)]
    reasoned = [e.text for _, e in with_content if isinstance(e, ReasoningDelta)]
    assert texts, "el modelo no llego a responder"
    last_reasoning = max(t for t, e in with_content if isinstance(e, ReasoningDelta))
    response = "".join(e.text for _, e in with_content if isinstance(e, TextDelta))
    with capsys.disabled():
        print(
            f"\n[razonamiento real] modelo={model} "
            f"primer_razonamiento={with_content[0][0]:.2f}s "
            f"primer_texto={min(texts):.2f}s "
            f"ultimo_razonamiento={last_reasoning:.2f}s "
            f"total={events[-1][0]:.2f}s "
            f"caracteres_razonados={len(''.join(reasoned))} "
            f"respuesta={response.strip()!r}"
        )
