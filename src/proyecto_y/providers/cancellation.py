"""Permite cancelar mientras llega la respuesta."""

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable

from proyecto_y.domain.streaming import CancelToken


async def until_cancelled[T](
    source: AsyncIterator[T],
    cancel: CancelToken,
    on_cancel: Callable[[], Awaitable[None]] | None = None,
) -> AsyncGenerator[T, None]:
    iterator = source.__aiter__()
    cancel_wait = asyncio.create_task(cancel.wait())
    exhausted = False
    try:
        while True:
            following: asyncio.Task[T] = asyncio.ensure_future(iterator.__anext__())
            finished_items, _ = await asyncio.wait({following, cancel_wait}, return_when=asyncio.FIRST_COMPLETED)
            if cancel_wait in finished_items:
                following.cancel()
                if following.done() and not following.cancelled():
                    following.exception()
                return
            try:
                value = following.result()
            except StopAsyncIteration:
                exhausted = True
                return
            yield value
    finally:
        cancel_wait.cancel()
        if not exhausted and on_cancel is not None:
            await on_cancel()
