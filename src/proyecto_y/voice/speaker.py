"""Lee en voz alta la respuesta mientras llega."""

import asyncio
import contextlib
from collections.abc import Callable
from concurrent.futures import Executor
from dataclasses import dataclass
from typing import Protocol

from proyecto_y.domain.streaming import (
    DENIED_REASON,
    SPEAK_ACTION,
    CancelToken,
    VoiceDone,
)
from proyecto_y.voice.engines import AudioChunk, TtsEngine, VoiceError
from proyecto_y.voice.sentences import Segmenter
from proyecto_y.voice.spoken_text import for_speaking

SPEAK_TRIGGER = "voz:hablar"
CUT_REASON = "cortado"
NO_GATE = "un motor remoto necesita la puerta de la Frontera"


class TextGate(Protocol):
    async def cross_text(
        self, text: str, *, conv_id: int, destination: str, trigger: str, cancel: CancelToken
    ) -> bool: ...


@dataclass(slots=True)
class _Batch:
    conv_id: int
    characters: int
    remaining_ones: int
    seconds: float = 0.0
    usd_cost: float | None = None
    reason: str = ""
    truncated: bool = False


@dataclass(frozen=True, slots=True)
class _Job:
    generation: int
    conv_id: int
    sentence: str
    batch: _Batch | None = None


def _seconds(chunk: AudioChunk) -> float:
    if chunk.frequency <= 0:
        return 0.0
    return len(chunk.pcm) / (2 * chunk.frequency)


class Speaker:
    def __init__(
        self,
        engine: TtsEngine,
        executor: Executor,
        *,
        on_chunk: Callable[[int, AudioChunk], None],
        on_done: Callable[[int, VoiceDone], None],
        on_failure: Callable[[int, str], None],
        gate: TextGate | None = None,
        destination: str = "",
    ) -> None:
        if engine.is_remote and gate is None:
            raise ValueError(NO_GATE)
        self._engine = engine
        self._executor = executor
        self._on_chunk = on_chunk
        self._on_done = on_done
        self._on_failure = on_failure
        self._gate = gate
        self._destination = destination
        self.active: bool = True
        self._queue: asyncio.Queue[_Job] = asyncio.Queue()
        self._task: asyncio.Task[None] | None = None
        self._generation = 0
        self._turn_generation = 0
        self._segmenter = Segmenter()
        self._remote_text = ""
        self._notified_failure = False
        self._closed = False

    def begin(self, conv_id: int) -> None:
        if self._closed:
            return
        self._turn_generation = self._generation
        self._segmenter = Segmenter()
        self._remote_text = ""
        self._notified_failure = False

    def feed(self, conv_id: int, delta: str) -> None:
        if not self._reads():
            return
        if self._engine.is_remote:
            self._remote_text += delta
            return
        for sentence in self._segmenter.feed(delta):
            self._say(conv_id, sentence)

    async def finish(self, conv_id: int, cancel: CancelToken) -> None:
        if not self._reads():
            return
        if self._engine.is_remote:
            await self._finish_remote(conv_id, cancel)
            return
        rest = self._segmenter.empty_out()
        if rest is not None:
            self._say(conv_id, rest)

    def silence(self) -> None:
        self._generation += 1
        while not self._queue.empty():
            self._note(self._queue.get_nowait(), None, "", in_force=False)

    async def close(self) -> None:
        self._closed = True
        self.silence()
        task, self._task = self._task, None
        if task is None:
            return
        if not task.done():
            task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await task

    def _reads(self) -> bool:
        return self.active and not self._closed and self._turn_generation == self._generation

    def _say(self, conv_id: int, text: str) -> None:
        sentence = for_speaking(text)
        if not sentence:
            return
        self._enqueue(_Job(self._generation, conv_id, sentence))

    def _enqueue(self, job: _Job) -> None:
        self._queue.put_nowait(job)
        if self._task is None:
            self._task = asyncio.get_running_loop().create_task(self._consume())

    async def _consume(self) -> None:
        while True:
            job = await self._queue.get()
            try:
                await self._attend(job)
            except Exception as error:
                self._notify_failure(job.conv_id, f"{type(error).__name__}: {error}")

    async def _attend(self, job: _Job) -> None:
        loop = asyncio.get_running_loop()
        chunk: AudioChunk | None = None
        reason = ""
        try:
            chunk = await loop.run_in_executor(self._executor, self._engine.speak, job.sentence)
        except VoiceError as error:
            reason = error.reason
        except Exception as error:
            reason = f"{type(error).__name__}: {error}"
        in_force = job.generation == self._generation
        try:
            if not in_force:
                return
            if chunk is None:
                self._notify_failure(job.conv_id, reason)
            else:
                self._on_chunk(job.conv_id, chunk)
        finally:
            self._note(job, chunk, reason, in_force=in_force)

    def _notify_failure(self, conv_id: int, reason: str) -> None:
        if self._notified_failure:
            return
        self._notified_failure = True
        with contextlib.suppress(Exception):
            self._on_failure(conv_id, reason)

    def _note(self, job: _Job, chunk: AudioChunk | None, reason: str, *, in_force: bool) -> None:
        batch = job.batch
        if batch is None:
            return
        batch.remaining_ones -= 1
        if chunk is not None:
            batch.seconds += _seconds(chunk)
            if chunk.usd_cost is not None:
                batch.usd_cost = (batch.usd_cost or 0.0) + chunk.usd_cost
        if not in_force:
            batch.truncated = True
        elif chunk is None and not batch.reason:
            batch.reason = reason
        if batch.remaining_ones == 0:
            self._close_batch(batch)

    def _close_batch(self, batch: _Batch) -> None:
        self._notify_done(
            batch.conv_id,
            VoiceDone(
                self._destination,
                SPEAK_ACTION,
                batch.seconds,
                batch.characters,
                batch.usd_cost,
                reason=CUT_REASON if batch.truncated else batch.reason,
            ),
        )

    def _notify_done(self, conv_id: int, done_item: VoiceDone) -> None:
        with contextlib.suppress(Exception):
            self._on_done(conv_id, done_item)

    async def _finish_remote(self, conv_id: int, cancel: CancelToken) -> None:
        text, self._remote_text = self._remote_text, ""
        sentences = self._speakable_sentences(text)
        if not sentences:
            return
        generation = self._generation
        if self._gate is not None and not await self._gate.cross_text(
            text,
            conv_id=conv_id,
            destination=self._destination,
            trigger=SPEAK_TRIGGER,
            cancel=cancel,
        ):
            self._notify_done(
                conv_id,
                VoiceDone(
                    self._destination,
                    SPEAK_ACTION,
                    0.0,
                    len(text),
                    None,
                    denied=True,
                    reason=DENIED_REASON,
                ),
            )
            return
        if generation != self._generation:
            return
        batch = _Batch(conv_id=conv_id, characters=len(text), remaining_ones=len(sentences))
        for sentence in sentences:
            self._enqueue(_Job(generation, conv_id, sentence, batch))

    def _speakable_sentences(self, text: str) -> list[str]:
        segmenter = Segmenter()
        raw_items = segmenter.feed(text)
        rest = segmenter.empty_out()
        if rest is not None:
            raw_items.append(rest)
        return [sentence for sentence in (for_speaking(raw_text) for raw_text in raw_items) if sentence]
