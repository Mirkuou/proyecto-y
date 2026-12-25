"""Abre y cierra los motores de voz."""

from __future__ import annotations

import asyncio
import contextlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from typing import Any

from proyecto_y.domain.streaming import VoiceDone
from proyecto_y.voice.config import VoiceConfig
from proyecto_y.voice.engines import (
    SILENCE_THRESHOLD,
    Audio,
    ModelFile,
    SttEngine,
    TtsEngine,
    VoiceError,
)

TRANSCRIBE_TRIGGER = "voz:transcribir"
RMS_SILENCE_THRESHOLD = SILENCE_THRESHOLD


def audio_excerpt(audio: Audio) -> str:
    return f"🎤 {audio.duration_s:.1f} s".replace(".", ",")


def spoken_excerpt(characters: int) -> str:
    return f"🔊 {characters} caracteres"


class TranscriptionFailed(VoiceError):
    def __init__(self, reason: str, done_item: VoiceDone) -> None:
        super().__init__(reason)
        self.done_item = done_item


def reason_of(error: BaseException) -> str:
    if isinstance(error, VoiceError):
        return error.reason
    return f"{type(error).__name__}: {error}"


Pending = tuple["asyncio.Future[Any]", ThreadPoolExecutor]


def collect_orphans(pending_ones: tuple[Pending, ...]) -> None:
    for future, executor in pending_ones:
        if future.cancelled():
            continue
        future.add_done_callback(partial(_close_orphan, executor))


def _close_orphan(executor: ThreadPoolExecutor, future: asyncio.Future[Any]) -> None:
    if future.cancelled() or future.exception() is not None:
        return
    engine = future.result()
    if engine is None:
        return
    with contextlib.suppress(RuntimeError):
        executor.submit(engine.close)


def _nothing() -> None:
    pass


ENGINE_CLOSE_SECONDS = 1.5


@dataclass(slots=True)
class VoiceWiring:
    config: VoiceConfig
    listen_executor: ThreadPoolExecutor
    speak_executor: ThreadPoolExecutor
    stt: SttEngine | None = None
    tts: TtsEngine | None = None
    missing: tuple[ModelFile, ...] = ()
    notices: tuple[str, ...] = ()
    remote_target: str = ""
    no_stt_reason: str = ""
    started: bool = False
    closed: bool = False

    async def close(self) -> tuple[str, ...]:
        if self.closed:
            return ()
        loop = asyncio.get_running_loop()
        deadline = f"{ENGINE_CLOSE_SECONDS:.1f}".replace(".", ",")
        notices: list[str] = []
        for executor, engine, function in (
            (self.listen_executor, self.stt, "oír"),
            (self.speak_executor, self.tts, "hablar"),
        ):
            expired = False
            closing = engine.close if engine is not None else _nothing
            try:
                await asyncio.wait_for(loop.run_in_executor(executor, closing), ENGINE_CLOSE_SECONDS)
            except TimeoutError:
                expired = True
                notices.append(f"El motor de {function} no soltó su hilo en {deadline} s; terminará por su cuenta")
            except Exception:
                pass
            executor.shutdown(wait=not expired, cancel_futures=expired)
        self.closed = True
        return tuple(notices)


def build_voice(config: VoiceConfig) -> VoiceWiring | None:
    if not config.active:
        return None
    return VoiceWiring(
        config=config,
        listen_executor=ThreadPoolExecutor(max_workers=1, thread_name_prefix="voz-oir"),
        speak_executor=ThreadPoolExecutor(max_workers=1, thread_name_prefix="voz-hablar"),
        remote_target=config.remote,
    )
