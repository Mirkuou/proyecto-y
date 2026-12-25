import io
import wave

import httpx

from proyecto_y.voice.engines import Audio, Transcription, VoiceError
from proyecto_y.voice.voice_http_errors import connection_error, error_http, validate_base_url


class OpenAiStt:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        *,
        destination: str = "openai",
        min_usd_rate: float | None = None,
        language: str = "es",
        client: httpx.Client | None = None,
    ) -> None:
        self.id = f"openai-stt:{model}"
        self.is_remote = True
        self._base_url = validate_base_url(base_url)
        self._api_key = api_key
        self._model = model
        self._destination = destination
        self._min_usd_rate = min_usd_rate
        self._language = language
        self._client = client or httpx.Client(timeout=httpx.Timeout(30.0, connect=10.0))

    def transcribe(self, audio: Audio) -> Transcription:
        if not audio.pcm:
            cost = 0.0 if self._min_usd_rate is not None else None
            return Transcription(text="", duration_s=0.0, usd_cost=cost)

        headers = {"Authorization": f"Bearer {self._api_key}"}
        field_names = {
            "model": self._model,
            "language": self._language,
            "response_format": "json",
        }
        files = {"file": ("voz.wav", _wav(audio), "audio/wav")}

        try:
            response = self._client.post(
                f"{self._base_url}/audio/transcriptions",
                headers=headers,
                data=field_names,
                files=files,
            )
        except httpx.HTTPError as error:
            raise connection_error(error, self._destination) from error

        if response.status_code >= 400:
            raise error_http(response, self._destination, self._api_key)

        try:
            text = response.json()["text"]
            if not isinstance(text, str):
                raise TypeError(text)
        except (ValueError, KeyError, TypeError) as error:
            raise VoiceError(f"{self._destination} respondió algo que no es una transcripción") from error

        cost = None
        if self._min_usd_rate is not None:
            cost = round(audio.duration_s / 60 * self._min_usd_rate, 6)
        return Transcription(text=text, duration_s=audio.duration_s, usd_cost=cost)

    def close(self) -> None:
        self._client.close()


def _wav(audio: Audio) -> bytes:
    memory = io.BytesIO()
    with wave.open(memory, "wb") as wav_file:
        wav_file.setnchannels(audio.channels)
        wav_file.setsampwidth(2)
        wav_file.setframerate(audio.frequency)
        wav_file.writeframes(audio.pcm)
    return memory.getvalue()
