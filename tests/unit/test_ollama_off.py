import httpx
import pytest


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost"])
async def test_no_unit_test_reaches_ollama_for_real(host: str) -> None:
    url = f"http://{host}:11434/api/tags"

    with pytest.raises(httpx.ConnectError, match="apagado para las pruebas"):
        httpx.get(url)
    async with httpx.AsyncClient() as client:
        with pytest.raises(httpx.ConnectError, match="apagado para las pruebas"):
            await client.get(url)
