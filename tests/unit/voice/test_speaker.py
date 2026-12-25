import asyncio
import contextlib
import threading
from collections.abc import AsyncIterator, Callable, Iterator
from concurrent.futures import Executor, ThreadPoolExecutor

import pytest

from proyecto_y.domain.streaming import CancelToken, VoiceDone
from proyecto_y.voice.engines import (
    Audio,
    AudioChunk,
    SttEngine,
    Transcription,
    TtsEngine,
    VoiceError,
    WordMark,
)
from proyecto_y.voice.speaker import SPEAK_TRIGGER, Speaker, TextGate

from .doubles import FakeSttEngine, FakeTtsEngine

DEADLINE_S = 2.0
DESTINATION = "openai"
CHOKED = "el reproductor se atraganto"


async def wait_for(condition: Callable[[], bool], deadline: float = DEADLINE_S) -> None:
    loop = asyncio.get_running_loop()
    boundary_limit = loop.time() + deadline
    while not condition():
        if loop.time() >= boundary_limit:
            raise AssertionError(f"la condicion no se cumplio en {deadline} s")
        await asyncio.sleep(0.01)


async def rest(rounds: int = 25) -> None:
    for _ in range(rounds):
        await asyncio.sleep(0.01)


class FakeDoor:
    def __init__(self, *, let_exit: bool = True, lock: asyncio.Event | None = None) -> None:
        self.let_exit = let_exit
        self.lock = lock
        self.entry = asyncio.Event()
        self.crossings: list[tuple[str, int, str, str, CancelToken]] = []

    async def cross_text(self, text: str, *, conv_id: int, destination: str, trigger: str, cancel: CancelToken) -> bool:
        self.crossings.append((text, conv_id, destination, trigger, cancel))
        self.entry.set()
        if self.lock is not None:
            await self.lock.wait()
        return self.let_exit


class Bank:
    def __init__(
        self,
        engine: FakeTtsEngine,
        executor: Executor,
        *,
        gate: TextGate | None = None,
        destination: str = "",
    ) -> None:
        self.engine = engine
        self.blow_up_chunk = 0
        self.blow_up_failure = 0
        self.blow_up_done = 0
        self.chunks: list[tuple[int, AudioChunk]] = []
        self.done_items: list[tuple[int, VoiceDone]] = []
        self.failures: list[tuple[int, str]] = []
        self.events: list[str] = []
        self.speaker = Speaker(
            engine,
            executor,
            on_chunk=self._chunk,
            on_done=self._done,
            on_failure=self._failure,
            gate=gate,
            destination=destination,
        )

    def _chunk(self, conv_id: int, chunk: AudioChunk) -> None:
        if self.blow_up_chunk > 0:
            self.blow_up_chunk -= 1
            raise RuntimeError(CHOKED)
        self.chunks.append((conv_id, chunk))
        self.events.append("trozo")

    def _done(self, conv_id: int, done_item: VoiceDone) -> None:
        if self.blow_up_done > 0:
            self.blow_up_done -= 1
            raise RuntimeError(CHOKED)
        self.done_items.append((conv_id, done_item))
        self.events.append("hecho")

    def _failure(self, conv_id: int, reason: str) -> None:
        if self.blow_up_failure > 0:
            self.blow_up_failure -= 1
            raise RuntimeError(CHOKED)
        self.failures.append((conv_id, reason))
        self.events.append("fallo")


@pytest.fixture
def executor() -> Iterator[ThreadPoolExecutor]:
    conn = ThreadPoolExecutor(max_workers=1)
    try:
        yield conn
    finally:
        conn.shutdown(wait=False, cancel_futures=True)


@pytest.fixture
async def bank(executor: ThreadPoolExecutor) -> AsyncIterator[Callable[..., Bank]]:
    created: list[Bank] = []

    def construct(
        engine: FakeTtsEngine | None = None,
        *,
        gate: TextGate | None = None,
        destination: str = "",
    ) -> Bank:
        box = Bank(engine or FakeTtsEngine(), executor, gate=gate, destination=destination)
        created.append(box)
        return box

    yield construct
    for box in created:
        await box.speaker.close()


async def test_two_phrases_yield_two_chunks_in_order(bank: Callable[..., Bank]) -> None:
    box = bank()
    box.speaker.begin(1)
    box.speaker.feed(1, "Hola. ")
    box.speaker.feed(1, "¿Qué tal? ")

    await wait_for(lambda: len(box.chunks) == 2)
    assert box.engine.sentences == ["Hola.", "¿Qué tal?"]
    assert [conv for conv, _ in box.chunks] == [1, 1]
    assert box.chunks[0][1].marks[0].text == "Hola."


async def test_first_chunk_plays_before_finishing(bank: Callable[..., Bank]) -> None:
    box = bank()
    box.speaker.begin(1)
    box.speaker.feed(1, "Hola. ")
    box.speaker.feed(1, "¿Qué tal? ")

    await wait_for(lambda: len(box.chunks) == 2)
    assert box.events == ["trozo", "trozo"]

    await box.speaker.finish(1, CancelToken())
    box.events.append("terminado")
    assert box.events == ["trozo", "trozo", "terminado"]


async def test_finish_emptying_the_rest_without_punctuation(bank: Callable[..., Bank]) -> None:
    box = bank()
    box.speaker.begin(1)
    box.speaker.feed(1, "Hola. ")
    box.speaker.feed(1, "¿Qué tal? ")
    box.speaker.feed(1, "Bien")
    await box.speaker.finish(1, CancelToken())

    await wait_for(lambda: len(box.chunks) == 3)
    assert box.engine.sentences == ["Hola.", "¿Qué tal?", "Bien"]


async def test_the_markdown_is_cleaned_before_synthesizing(bank: Callable[..., Bank]) -> None:
    box = bank()
    box.speaker.begin(1)
    box.speaker.feed(1, "**Hola** _mundo_. ")

    await wait_for(lambda: len(box.chunks) == 1)
    assert box.engine.sentences == ["Hola mundo."]


async def test_pure_text_does_not_produce_chunks(bank: Callable[..., Bank]) -> None:
    box = bank()
    box.speaker.begin(1)
    box.speaker.feed(1, "```x```")
    await box.speaker.finish(1, CancelToken())

    await rest()
    assert box.engine.sentences == []
    assert box.chunks == []


async def test_inactive_reading_does_not_enqueue_anything(bank: Callable[..., Bank]) -> None:
    box = bank()
    box.speaker.active = False
    box.speaker.begin(1)
    box.speaker.feed(1, "Hola. ")
    box.speaker.feed(1, "Bien")
    await box.speaker.finish(1, CancelToken())

    await rest()
    assert box.engine.sentences == []

    box.speaker.active = True
    box.speaker.begin(2)
    box.speaker.feed(2, "Ahora sí. ")
    await wait_for(lambda: box.engine.sentences == ["Ahora sí."])


async def test_shut_down_mid_turn_does_not_cross_or_synthesize(
    bank: Callable[..., Bank],
) -> None:
    gate = FakeDoor()
    box = bank(FakeTtsEngine(is_remote=True), gate=gate, destination=DESTINATION)
    box.speaker.begin(1)
    box.speaker.feed(1, "Hola. ¿Qué tal?")

    box.speaker.active = False
    await box.speaker.finish(1, CancelToken())

    await rest()
    assert gate.crossings == []
    assert box.engine.sentences == []
    assert box.done_items == []


async def test_silence_discards_current_chunk_and_clears_queue(
    bank: Callable[..., Bank],
) -> None:
    slow = threading.Event()
    box = bank(FakeTtsEngine(slow=slow))
    try:
        box.speaker.begin(1)
        box.speaker.feed(1, "Hola. ")
        await wait_for(lambda: box.engine.sentences == ["Hola."])
        box.speaker.feed(1, "¿Qué tal? ")

        box.speaker.silence()
        box.speaker.feed(1, "Sigo hablando. ")
        slow.set()

        await rest()
        assert box.chunks == []
        assert box.engine.sentences == ["Hola."]
    finally:
        slow.set()


async def test_starting_after_silencing_resumes_emitting(bank: Callable[..., Bank]) -> None:
    box = bank()
    box.speaker.begin(1)
    box.speaker.feed(1, "Hola. ")
    await wait_for(lambda: len(box.chunks) == 1)

    box.speaker.silence()
    box.speaker.begin(2)
    box.speaker.feed(2, "Otra vez. ")

    await wait_for(lambda: len(box.chunks) == 2)
    assert box.chunks[1][0] == 2


async def test_start_new_turn_does_not_discard_previous_audio(
    bank: Callable[..., Bank],
) -> None:
    slow = threading.Event()
    box = bank(FakeTtsEngine(slow=slow))
    try:
        box.speaker.begin(1)
        box.speaker.feed(1, "Hola. ")
        await wait_for(lambda: box.engine.sentences == ["Hola."])

        box.speaker.begin(2)
        slow.set()

        await wait_for(lambda: len(box.chunks) == 1)
        assert box.chunks[0][0] == 1
    finally:
        slow.set()


async def test_engine_failure_notifies_once_per_turn(bank: Callable[..., Bank]) -> None:
    box = bank(FakeTtsEngine(fail_at="mal"))
    box.speaker.begin(1)
    box.speaker.feed(1, "Esto va mal. ")
    box.speaker.feed(1, "Esto también va mal. ")

    await wait_for(lambda: len(box.engine.sentences) == 2)
    await rest()
    assert box.failures == [(1, "fallo en Esto va mal.")]
    assert box.chunks == []


async def test_loop_stays_alive_after_failure(bank: Callable[..., Bank]) -> None:
    box = bank(FakeTtsEngine(fail_at="mal"))
    box.speaker.begin(1)
    box.speaker.feed(1, "Esto va mal. ")
    await wait_for(lambda: len(box.failures) == 1)

    box.speaker.feed(1, "Esto va bien. ")
    await wait_for(lambda: len(box.chunks) == 1)
    assert box.chunks[0][0] == 1


async def test_the_failure_notice_rearms_on_the_next_turn(
    bank: Callable[..., Bank],
) -> None:
    box = bank(FakeTtsEngine(fail_at="mal"))
    box.speaker.begin(1)
    box.speaker.feed(1, "Esto va mal. ")
    await wait_for(lambda: len(box.failures) == 1)

    box.speaker.begin(2)
    box.speaker.feed(2, "Esto va mal también. ")
    await wait_for(lambda: len(box.failures) == 2)
    assert [conv for conv, _ in box.failures] == [1, 2]


async def test_non_voice_error_also_notifies(bank: Callable[..., Bank]) -> None:
    engine = FakeTtsEngine()

    def blow_up(sentence: str) -> AudioChunk:
        engine.sentences.append(sentence)
        raise RuntimeError("el hilo se fue")

    engine.speak = blow_up  # type: ignore[method-assign]
    box = bank(engine)
    box.speaker.begin(1)
    box.speaker.feed(1, "Hola. ")

    await wait_for(lambda: len(box.failures) == 1)
    assert box.failures == [(1, "RuntimeError: el hilo se fue")]


async def test_a_delivery_that_blows_up_does_not_leave_the_speaker_mute(
    bank: Callable[..., Bank],
) -> None:
    box = bank()
    box.blow_up_chunk = 1
    box.speaker.begin(1)
    box.speaker.feed(1, "Hola. ")
    box.speaker.feed(1, "¿Qué tal? ")

    await wait_for(lambda: len(box.chunks) == 1)
    assert box.engine.sentences == ["Hola.", "¿Qué tal?"]
    assert box.chunks[0][1].marks[0].text == "¿Qué"
    assert box.failures == [(1, f"RuntimeError: {CHOKED}")]

    await box.speaker.close()


async def test_a_failure_that_blows_up_also_does_not_leave_speaker_mute(
    bank: Callable[..., Bank],
) -> None:
    box = bank()
    box.blow_up_chunk = 1
    box.blow_up_failure = 1
    box.speaker.begin(1)
    box.speaker.feed(1, "Hola. ")
    box.speaker.feed(1, "¿Qué tal? ")

    await wait_for(lambda: len(box.chunks) == 1)
    assert box.engine.sentences == ["Hola.", "¿Qué tal?"]
    assert box.chunks[0][1].marks[0].text == "¿Qué"
    assert box.failures == []


async def test_a_fact_that_blows_up_does_not_kill_consumer(
    bank: Callable[..., Bank],
) -> None:
    gate = FakeDoor()
    box = bank(FakeTtsEngine(is_remote=True, cost=0.001), gate=gate, destination=DESTINATION)
    box.blow_up_done = 1

    box.speaker.begin(1)
    box.speaker.feed(1, "Hola.")
    await box.speaker.finish(1, CancelToken())
    await wait_for(lambda: len(box.chunks) == 1)

    box.speaker.begin(2)
    box.speaker.feed(2, "Adiós.")
    await box.speaker.finish(2, CancelToken())

    await wait_for(lambda: len(box.done_items) == 1)
    assert box.done_items[0][0] == 2, "el segundo turno se anuncia: el primero se perdio, no el resto"
    assert [conv for conv, _ in box.chunks] == [1, 2]
    assert box.failures == []


async def test_a_chunk_with_zero_frequency_does_not_blow_up_the_counter(
    bank: Callable[..., Bank],
) -> None:
    gate = FakeDoor()
    box = bank(
        FakeTtsEngine(is_remote=True, frequency=0, cost=0.001),
        gate=gate,
        destination=DESTINATION,
    )
    box.speaker.begin(1)
    box.speaker.feed(1, "Hola.")
    await box.speaker.finish(1, CancelToken())

    await wait_for(lambda: len(box.done_items) == 1)
    done_item = box.done_items[0][1]
    assert done_item.seconds == 0.0
    assert done_item.usd_cost == pytest.approx(0.001)
    assert box.failures == []


def test_a_remote_engine_without_door_is_not_constructed(executor: ThreadPoolExecutor) -> None:
    with pytest.raises(ValueError, match="Frontera"):
        Speaker(
            FakeTtsEngine(is_remote=True),
            executor,
            on_chunk=lambda conv_id, chunk: None,
            on_done=lambda conv_id, done_item: None,
            on_failure=lambda conv_id, reason: None,
        )


async def test_remote_does_not_synthesize_anything_until_finished(bank: Callable[..., Bank]) -> None:
    gate = FakeDoor()
    box = bank(FakeTtsEngine(is_remote=True), gate=gate, destination=DESTINATION)
    box.speaker.begin(1)
    box.speaker.feed(1, "Hola. ")
    box.speaker.feed(1, "¿Qué tal? ")

    await rest()
    assert box.engine.sentences == []
    assert gate.crossings == []


async def test_remote_crosses_once_then_synthesizes_phrase_by_phrase(
    bank: Callable[..., Bank],
) -> None:
    gate = FakeDoor()
    box = bank(FakeTtsEngine(is_remote=True, cost=0.001), gate=gate, destination=DESTINATION)
    cancel = CancelToken()
    text = "Hola. ¿Qué tal?"

    box.speaker.begin(1)
    box.speaker.feed(1, "Hola. ")
    box.speaker.feed(1, "¿Qué tal?")
    await box.speaker.finish(1, cancel)
    await wait_for(lambda: len(box.done_items) == 1)

    assert gate.crossings == [(text, 1, DESTINATION, SPEAK_TRIGGER, cancel)]
    assert box.engine.sentences == ["Hola.", "¿Qué tal?"]
    assert box.events == ["trozo", "trozo", "hecho"]

    conv, done_item = box.done_items[0]
    assert conv == 1
    assert done_item.destination == DESTINATION
    assert done_item.action == "hablar"
    assert done_item.seconds == pytest.approx(0.2)
    assert done_item.characters == len(text)
    assert done_item.usd_cost == pytest.approx(0.002)
    assert done_item.denied is False
    assert done_item.reason == ""


async def test_raw_text_at_boundary_of_turn(bank: Callable[..., Bank]) -> None:
    gate = FakeDoor()
    box = bank(FakeTtsEngine(is_remote=True), gate=gate, destination=DESTINATION)
    text = "**Hola**. ```x``` ¿Qué tal?"

    box.speaker.begin(1)
    box.speaker.feed(1, text)
    await box.speaker.finish(1, CancelToken())
    await wait_for(lambda: len(box.done_items) == 1)

    assert [crossing[0] for crossing in gate.crossings] == [text]
    assert box.engine.sentences == ["Hola.", "¿Qué tal?"]
    assert box.done_items[0][1].characters == len(text)


async def test_remote_without_cost_leaves_cost_as_none(bank: Callable[..., Bank]) -> None:
    gate = FakeDoor()
    box = bank(FakeTtsEngine(is_remote=True), gate=gate, destination=DESTINATION)
    box.speaker.begin(1)
    box.speaker.feed(1, "Hola.")
    await box.speaker.finish(1, CancelToken())

    await wait_for(lambda: len(box.done_items) == 1)
    assert box.done_items[0][1].usd_cost is None


async def test_remote_denied_does_not_call_engine(bank: Callable[..., Bank]) -> None:
    gate = FakeDoor(let_exit=False)
    box = bank(FakeTtsEngine(is_remote=True), gate=gate, destination=DESTINATION)
    text = "Hola. ¿Qué tal?"

    box.speaker.begin(1)
    box.speaker.feed(1, text)
    await box.speaker.finish(1, CancelToken())

    await rest()
    assert box.engine.sentences == []
    assert len(gate.crossings) == 1
    assert box.done_items == [
        (1, VoiceDone(DESTINATION, "hablar", 0.0, len(text), None, True, "Frontera: no se envió"))
    ]


async def test_remote_without_speachable_does_not_cross_or_announce_anything(
    bank: Callable[..., Bank],
) -> None:
    gate = FakeDoor()
    box = bank(FakeTtsEngine(is_remote=True), gate=gate, destination=DESTINATION)
    box.speaker.begin(1)
    box.speaker.feed(1, "```x```")
    await box.speaker.finish(1, CancelToken())

    await rest()
    assert gate.crossings == []
    assert box.engine.sentences == []
    assert box.done_items == []


async def test_terminating_without_starting_announces_nothing(bank: Callable[..., Bank]) -> None:
    gate = FakeDoor()
    box = bank(FakeTtsEngine(is_remote=True), gate=gate, destination=DESTINATION)

    await box.speaker.finish(1, CancelToken())

    await rest()
    assert gate.crossings == []
    assert box.done_items == []


async def test_terminating_twice_does_not_announce_two_egresses(bank: Callable[..., Bank]) -> None:
    gate = FakeDoor()
    box = bank(FakeTtsEngine(is_remote=True), gate=gate, destination=DESTINATION)
    box.speaker.begin(1)
    box.speaker.feed(1, "Hola.")
    await box.speaker.finish(1, CancelToken())
    await wait_for(lambda: len(box.done_items) == 1)

    await box.speaker.finish(1, CancelToken())

    await rest()
    assert len(gate.crossings) == 1
    assert len(box.done_items) == 1


async def test_remote_engine_failure_leaves_reason_in_line(
    bank: Callable[..., Bank],
) -> None:
    gate = FakeDoor()
    box = bank(FakeTtsEngine(is_remote=True, fail_at="mal"), gate=gate, destination=DESTINATION)
    box.speaker.begin(1)
    box.speaker.feed(1, "Esto va mal. Esto va bien.")
    await box.speaker.finish(1, CancelToken())

    await wait_for(lambda: len(box.done_items) == 1)
    done_item = box.done_items[0][1]
    assert done_item.reason == "fallo en Esto va mal."
    assert done_item.denied is False
    assert done_item.seconds == pytest.approx(0.1)
    assert box.failures == [(1, "fallo en Esto va mal.")]


async def test_silence_halfway_through_remote_batch_records_whats_synthesized(
    bank: Callable[..., Bank],
) -> None:
    slow = threading.Event()
    gate = FakeDoor()
    box = bank(
        FakeTtsEngine(is_remote=True, slow=slow, cost=0.001),
        gate=gate,
        destination=DESTINATION,
    )
    text = "Hola. ¿Qué tal?"
    try:
        box.speaker.begin(1)
        box.speaker.feed(1, text)
        await box.speaker.finish(1, CancelToken())
        await wait_for(lambda: box.engine.sentences == ["Hola."])

        box.speaker.silence()
        slow.set()

        await wait_for(lambda: len(box.done_items) == 1)
    finally:
        slow.set()

    assert box.chunks == []
    assert box.engine.sentences == ["Hola."]
    done_item = box.done_items[0][1]
    assert done_item.seconds == pytest.approx(0.1)
    assert done_item.usd_cost == pytest.approx(0.001)
    assert done_item.characters == len(text)
    assert done_item.reason == "cortado"
    assert done_item.denied is False


async def test_silence_while_boundary_decides_doesnt_synthesize_anything(
    bank: Callable[..., Bank],
) -> None:
    lock = asyncio.Event()
    gate = FakeDoor(lock=lock)
    box = bank(FakeTtsEngine(is_remote=True), gate=gate, destination=DESTINATION)
    box.speaker.begin(1)
    box.speaker.feed(1, "Hola. ¿Qué tal?")
    task = asyncio.create_task(box.speaker.finish(1, CancelToken()))
    try:
        await gate.entry.wait()
        box.speaker.silence()
        lock.set()
        await task

        await rest()
        assert box.engine.sentences == []
        assert box.done_items == []
    finally:
        lock.set()
        await task


async def test_a_remote_batch_with_a_chunk_that_blows_up_closes_its_account_anyway(
    bank: Callable[..., Bank],
) -> None:
    gate = FakeDoor()
    box = bank(FakeTtsEngine(is_remote=True, cost=0.001), gate=gate, destination=DESTINATION)
    box.blow_up_chunk = 1
    text = "Hola. ¿Qué tal?"

    box.speaker.begin(1)
    box.speaker.feed(1, text)
    await box.speaker.finish(1, CancelToken())

    await wait_for(lambda: len(box.done_items) == 1)
    assert box.engine.sentences == ["Hola.", "¿Qué tal?"]
    assert len(box.chunks) == 1
    done_item = box.done_items[0][1]
    assert done_item.seconds == pytest.approx(0.2), "los dos trozos se sintetizaron y se cobraron"
    assert done_item.usd_cost == pytest.approx(0.002)
    assert done_item.characters == len(text)
    assert done_item.denied is False
    assert done_item.reason == ""
    assert box.failures == [(1, f"RuntimeError: {CHOKED}")]


async def test_close_does_not_leave_live_tasks(bank: Callable[..., Bank]) -> None:
    unstart = asyncio.all_tasks()
    box = bank()
    box.speaker.begin(1)
    box.speaker.feed(1, "Hola. ")
    box.speaker.feed(1, "¿Qué tal? ")
    box.speaker.feed(1, "Muy bien. ")
    await wait_for(lambda: len(box.chunks) == 3)
    assert len(asyncio.all_tasks()) == len(unstart) + 1

    await box.speaker.close()
    assert asyncio.all_tasks() == unstart


async def test_closing_twice_does_not_complain(bank: Callable[..., Bank]) -> None:
    box = bank()
    box.speaker.begin(1)
    box.speaker.feed(1, "Hola. ")
    await wait_for(lambda: len(box.chunks) == 1)

    await box.speaker.close()
    await box.speaker.close()


async def test_close_without_having_speoken_never_does_not_complain(bank: Callable[..., Bank]) -> None:
    box = bank()
    await box.speaker.close()


async def test_close_does_not_complain_about_a_task_that_already_died(
    bank: Callable[..., Bank],
) -> None:
    box = bank()
    box.speaker.begin(1)
    box.speaker.feed(1, "Hola. ")
    await wait_for(lambda: len(box.chunks) == 1)

    async def die() -> None:
        raise RuntimeError("el consumidor se fue")

    alive = box.speaker._task
    assert alive is not None
    alive.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await alive
    dead = asyncio.get_running_loop().create_task(die())
    box.speaker._task = dead
    await wait_for(dead.done)

    await box.speaker.close()


async def test_after_speaker_close_does_not_resurrect(bank: Callable[..., Bank]) -> None:
    box = bank()
    box.speaker.begin(1)
    box.speaker.feed(1, "Hola. ")
    await wait_for(lambda: len(box.chunks) == 1)
    await box.speaker.close()
    tasks = asyncio.all_tasks()

    box.speaker.begin(2)
    box.speaker.feed(2, "¿Sigues ahí? ")
    await box.speaker.finish(2, CancelToken())

    await rest()
    assert box.engine.sentences == ["Hola."]
    assert asyncio.all_tasks() == tasks


static_tts: TtsEngine = FakeTtsEngine()
static_stt: SttEngine = FakeSttEngine()


def test_doubles_satisfy_protocols() -> None:
    assert isinstance(FakeTtsEngine(), TtsEngine)
    assert isinstance(FakeSttEngine(), SttEngine)


def test_the_fake_tts_returns_one_hundred_milliseconds_per_sentence() -> None:
    chunk = FakeTtsEngine(cost=0.5).speak("Hola mundo.")
    assert len(chunk.pcm) / (2 * chunk.frequency) == pytest.approx(0.1)
    assert chunk.usd_cost == 0.5


def test_the_fake_tts_accepts_another_frequency_and_other_brands() -> None:
    marks = (WordMark("hola", 0.0, 0.2),)
    chunk = FakeTtsEngine(frequency=8000, marks=marks).speak("Hola mundo.")

    assert chunk.frequency == 8000
    assert len(chunk.pcm) == 2 * int(0.1 * 8000)
    assert chunk.marks == marks


def test_fake_stt_returns_audio_duration_and_notes_what_was_heard() -> None:
    engine = FakeSttEngine(text="hola mundo", cost=0.5)
    audio = Audio(pcm=b"\x00\x00" * 16000)

    assert engine.transcribe(audio) == Transcription("hola mundo", 1.0, 0.5)
    assert engine.audios == [audio]


def test_fake_stt_with_error_throws_voice_error() -> None:
    with pytest.raises(VoiceError, match="sin red"):
        FakeSttEngine(error="sin red").transcribe(Audio(b""))
