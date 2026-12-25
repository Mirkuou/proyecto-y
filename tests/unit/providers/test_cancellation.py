import asyncio
import contextlib
from collections.abc import AsyncIterator

import pytest

from proyecto_y.domain.streaming import CancelToken
from proyecto_y.providers.cancellation import until_cancelled


async def _slow(delay: float, n: int = 100) -> AsyncIterator[int]:
    for i in range(n):
        await asyncio.sleep(delay)
        yield i


async def test_pass_all_if_not_cancelled() -> None:
    output = [v async for v in until_cancelled(_slow(0.0, n=5), CancelToken())]
    assert output == [0, 1, 2, 3, 4]


async def test_stops_on_cancel() -> None:
    cancel = CancelToken()
    output: list[int] = []

    async def consume() -> None:
        async for v in until_cancelled(_slow(0.01), cancel):
            output.append(v)

    task = asyncio.create_task(consume())
    await asyncio.sleep(0.05)
    cancel.cancel()
    await asyncio.wait_for(task, timeout=2.0)
    assert 0 < len(output) < 100


async def test_stops_even_if_source_has_not_yet_emitted_anything() -> None:
    cancel = CancelToken()

    async def consume() -> list[int]:
        return [v async for v in until_cancelled(_slow(30.0), cancel)]

    task = asyncio.create_task(consume())
    await asyncio.sleep(0.05)
    cancel.cancel()
    assert await asyncio.wait_for(task, timeout=2.0) == []


async def test_calls_closing_on_cancel() -> None:
    closed = asyncio.Event()

    async def close() -> None:
        closed.set()

    cancel = CancelToken()

    async def consume() -> None:
        async for _ in until_cancelled(_slow(30.0), cancel, on_cancel=close):
            pass

    task = asyncio.create_task(consume())
    await asyncio.sleep(0.05)
    cancel.cancel()
    await asyncio.wait_for(task, timeout=2.0)
    assert closed.is_set()


async def test_does_not_call_close_if_ending_alone() -> None:
    call = False

    async def close() -> None:
        nonlocal call
        call = True

    async for _ in until_cancelled(_slow(0.0, n=2), CancelToken(), on_cancel=close):
        pass
    assert call is False


async def test_calls_closing_if_consumer_abandons_loop() -> None:
    closed = asyncio.Event()

    async def close() -> None:
        closed.set()

    generator = until_cancelled(_slow(0.0), CancelToken(), on_cancel=close)
    async for _ in generator:
        break
    await generator.aclose()
    assert closed.is_set()


async def test_calls_closing_if_task_that_consumes_is_cancelled() -> None:
    closed = asyncio.Event()

    async def close() -> None:
        closed.set()

    async def consume() -> None:
        async for _ in until_cancelled(_slow(30.0), CancelToken(), on_cancel=close):
            pass

    with contextlib.suppress(TimeoutError):
        await asyncio.wait_for(consume(), timeout=0.05)
    assert closed.is_set()


async def test_an_stopasynciteration_from_the_consumer_does_not_swallow_it() -> None:
    class Signal(StopAsyncIteration):
        pass

    generator = until_cancelled(_slow(0.0), CancelToken())
    await generator.__anext__()
    with pytest.raises(RuntimeError) as info:
        await generator.athrow(Signal("no me tragues"))
    assert isinstance(info.value.__cause__, Signal)


async def test_accepts_a_source_whose_next_is_not_a_native_coroutine() -> None:
    class _RareWait:
        def __init__(self, coro):
            self._coro = coro

        def __await__(self):
            return self._coro.__await__()

    class _NonNativeIterator:
        def __init__(self, values: list[int]) -> None:
            self._values = iter(values)

        def __aiter__(self) -> "_NonNativeIterator":
            return self

        def __anext__(self) -> _RareWait:
            async def _following() -> int:
                try:
                    return next(self._values)
                except StopIteration:
                    raise StopAsyncIteration from None

            return _RareWait(_following())

    source = _NonNativeIterator([1, 2, 3])
    output = [v async for v in until_cancelled(source, CancelToken())]
    assert output == [1, 2, 3]
