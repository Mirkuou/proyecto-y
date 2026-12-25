import httpx

from proyecto_y.voice.engines import AudioChunk, VoiceError
from proyecto_y.voice.voice_http_errors import connection_error, error_http, validate_base_url


class OpenAiTts:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        voice: str,
        *,
        destination: str = "openai",
        mchar_usd_rate: float | None = None,
        instructions: str = "",
        client: httpx.Client | None = None,
    ) -> None:
        self.id = f"openai-tts:{model}"
        self.is_remote = True
        self._base_url = validate_base_url(base_url)
        self._api_key = api_key
        self._model = model
        self._voice = voice
        self._destination = destination
        self._mchar_usd_rate = mchar_usd_rate
        self._instructions = instructions
        self._client = client or httpx.Client(timeout=httpx.Timeout(30.0, connect=10.0))

    def speak(self, sentence: str) -> AudioChunk:
        headers = {"Authorization": f"Bearer {self._api_key}"}
        body = {
            "model": self._model,
            "voice": self._voice,
            "input": sentence,
            "response_format": "pcm",
        }
        if self._instructions:
            body["instructions"] = self._instructions

        try:
            response = self._client.post(f"{self._base_url}/audio/speech", headers=headers, json=body)
        except httpx.HTTPError as error:
            raise connection_error(error, self._destination) from error

        if response.status_code >= 400:
            raise error_http(response, self._destination, self._api_key)

        pcm = response.content
        if not pcm:
            raise VoiceError(f"{self._destination} devolvió audio vacío")

        cost = None
        if self._mchar_usd_rate is not None:
            cost = len(sentence) * self._mchar_usd_rate / 1_000_000
        return AudioChunk(pcm=pcm, frequency=24000, marks=(), usd_cost=cost)

    def close(self) -> None:
        self._client.close()
