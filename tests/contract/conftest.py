from collections.abc import Callable

import pytest

from proyecto_y.providers.base import ModelProvider
from proyecto_y.providers.fake import FakeProvider

Factory = Callable[..., ModelProvider]


@pytest.fixture(
    params=[
        pytest.param("fake", id="fake"),
        pytest.param("ollama", id="ollama", marks=pytest.mark.integration),
        pytest.param("anthropic", id="anthropic", marks=pytest.mark.integration),
        pytest.param("openai", id="openai", marks=pytest.mark.integration),
    ]
)
def factory(request: pytest.FixtureRequest) -> Factory:
    if request.param == "fake":
        return lambda **kw: FakeProvider(**kw)

    if request.param == "ollama":
        from proyecto_y.providers.ollama import OllamaProvider

        return lambda **kw: OllamaProvider(model="qwen3.5:9b")

    from proyecto_y.config.secrets import get_api_key

    key = get_api_key(request.param)
    if not key:
        pytest.skip(f"sin clave para {request.param} en el Credential Manager")

    if request.param == "anthropic":
        from proyecto_y.providers.anthropic_provider import AnthropicProvider

        return lambda **kw: AnthropicProvider(model="claude-sonnet-4-5", api_key=key)

    from proyecto_y.providers.openai_compatible import OpenAiCompatibleProvider

    return lambda **kw: OpenAiCompatibleProvider(
        name="openai",
        model="gpt-5",
        base_url="https://api.openai.com/v1",
        api_key=key,
        reasoning_effort="none",
    )
