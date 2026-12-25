"""Colorea el código en otro proceso, con tiempo límite."""

import contextlib
import importlib
import json
import queue
import re
import struct
import subprocess
import sys
import threading
import time
import weakref
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import IO, Any, Literal

MODULE = "proyecto_y.app.highlighter"
PROTOCOL = 1
HEADER = struct.Struct(">I")
MAX_MESSAGE = 8 * 1024 * 1024
MAX_KINDS = 512
TYPE_DEPTH = 8
_PART = re.compile(r"[A-Z][A-Za-z0-9_]{0,63}")

OPTIONS = {
    "stripnl": False,
    "stripall": False,
    "ensurenl": False,
    "handlecodeblocks": False,
    "handle_annotateds": False,
}

EXCLUDED = frozenset(
    {
        "HttpLexer",
        "MIMELexer",
        "NotmuchLexer",
        "PostgresLexer",
        "PlPgsqlLexer",
        "PostgresConsoleLexer",
        "WikitextLexer",
        "RawTokenLexer",
    }
)

LOADED = b'{"cargado":1}'
WARM_UP = "x\n"


def encode(datum: object) -> bytes:
    body = json.dumps(datum, ensure_ascii=False, separators=(",", ":")).encode("utf-8", "surrogatepass")
    return HEADER.pack(len(body)) + body


def _exact(stream: IO[bytes], how_many: int) -> bytes | None:
    chunks: list[bytes] = []
    missing_part = how_many
    while missing_part:
        chunk = stream.read(missing_part)
        if not chunk:
            return None
        chunks.append(chunk)
        missing_part -= len(chunk)
    return b"".join(chunks)


class BrokenMessage(Exception):
    pass


def read_raw(stream: IO[bytes]) -> bytes | None:
    header = _exact(stream, HEADER.size)
    if header is None:
        return None
    (length,) = HEADER.unpack(header)
    if length > MAX_MESSAGE:
        raise BrokenMessage(length)
    return _exact(stream, length)


def decode(raw_value: bytes) -> object:
    try:
        return json.loads(raw_value.decode("utf-8", "surrogatepass"))
    except RecursionError as error:
        raise ValueError("demasiado anidado") from error


@lru_cache(maxsize=64)
def instance(category: str) -> Any:
    from pygments.lexers import LEXERS

    row = LEXERS.get(category)
    if row is None or category in EXCLUDED:
        return None
    lexer = getattr(importlib.import_module(row[0]), category)(**OPTIONS)
    with contextlib.suppress(Exception):
        for _card in lexer.get_tokens(WARM_UP):
            pass
    return lexer


def tokenize(lexer: Any, text: str, limit: int) -> dict[str, object]:
    added = not text.endswith("\n")
    boundary_limit = limit + 1 if added else limit
    indices: dict[Any, int] = {}
    kinds: list[int] = []
    values: list[str] = []
    try:
        for kind, value in lexer.get_tokens(text + "\n" if added else text):
            if len(values) >= boundary_limit:
                return {"estado": "demasiadas"}
            kinds.append(indices.setdefault(kind, len(indices)))
            values.append(value)
    except Exception:
        return {"estado": "error"}
    if added:
        while values and not values[-1]:
            values.pop()
            kinds.pop()
        if values and values[-1].endswith("\n"):
            values[-1] = values[-1][:-1]
            if not values[-1]:
                values.pop()
                kinds.pop()
    if len(values) > limit:
        return {"estado": "demasiadas"}
    if "".join(values) != text:
        return {"estado": "no_reconstruye"}
    return {"estado": "ok", "tipos": [list(kind) for kind in indices], "t": kinds, "v": values}


def respond(http_request: object) -> Iterator[bytes]:
    ident = http_request.get("id") if isinstance(http_request, dict) else None
    category = http_request.get("lexer") if isinstance(http_request, dict) else None
    text = http_request.get("texto") if isinstance(http_request, dict) else None
    limit = http_request.get("tope") if isinstance(http_request, dict) else None
    if not (type(ident) is int and isinstance(category, str) and isinstance(text, str) and type(limit) is int):
        yield encode({"estado": "mala"})
        return
    try:
        lexer = instance(category)
    except Exception:
        yield encode({"id": ident, "estado": "error"})
        return
    if lexer is None:
        yield encode({"id": ident, "estado": "desconocido"})
        return
    yield HEADER.pack(len(LOADED)) + LOADED
    yield encode({"id": ident, **tokenize(lexer, text, limit)})


def main() -> int:
    entry = sys.stdin.buffer if sys.stdin is not None else None
    output = sys.stdout.buffer if sys.stdout is not None else None
    if entry is None or output is None:
        return 1
    sys.stdout = sys.stderr
    import pygments.lexers  # noqa: F401

    output.write(encode({"listo": PROTOCOL}))
    output.flush()
    while True:
        try:
            raw_value = read_raw(entry)
        except BrokenMessage:
            return 1
        if raw_value is None:
            return 0
        try:
            http_request = decode(raw_value)
        except ValueError:
            http_request = None
        for message in respond(http_request):
            output.write(message)
            output.flush()


State = Literal["ok", "sin", "no_intentado"]


@dataclass(frozen=True, slots=True)
class Response:
    state: State
    cards: list[tuple[Any, str]] | None = None
    cost: float = 0.0


NOT_ATTEMPTED = Response("no_intentado")

STARTUP_WAIT = 2.0
LOAD_WAIT = 1.0
FAILED_STARTS = 3
CLOSE_WAIT = 1.0
GRAIN = 0.02

_READY = object()
_LOADED = object()
_BROKEN = object()
_PAST = object()


def child_order() -> list[str] | None:
    if getattr(sys, "frozen", False) or not sys.executable:
        return None
    return [sys.executable, "-I", "-m", MODULE]


def _close_process(process: "subprocess.Popen[bytes]") -> None:
    with contextlib.suppress(OSError, ValueError):
        if process.stdin is not None:
            process.stdin.close()
    try:
        process.wait(CLOSE_WAIT)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(OSError):
            process.kill()


def _converse(
    process: "subprocess.Popen[bytes]",
    requests: "queue.SimpleQueue[bytes | None]",
    responses: "queue.SimpleQueue[object]",
) -> None:
    output = process.stdout
    entry = process.stdin
    try:
        if output is None or entry is None:
            return
        greeting = read_raw(output)
        if greeting is None or decode(greeting) != {"listo": PROTOCOL}:
            return
        responses.put(_READY)
        while (http_request := requests.get()) is not None:
            entry.write(http_request)
            entry.flush()
            raw_value = read_raw(output)
            if raw_value == LOADED:
                responses.put(_LOADED)
                raw_value = read_raw(output)
            if raw_value is None:
                return
            responses.put(raw_value)
    except BrokenMessage:
        responses.put(_BROKEN)
    except (OSError, ValueError):
        return
    finally:
        responses.put(None)
        with contextlib.suppress(OSError):
            if output is not None:
                output.close()


class _Child:
    def __init__(self, order: Sequence[str], launch: Callable[..., Any]) -> None:
        self.process: subprocess.Popen[bytes] = launch(
            list(order),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        self.launched = time.monotonic()
        self.ready = False
        self._ident = 0
        self._requests: queue.SimpleQueue[bytes | None] = queue.SimpleQueue()
        self._responses: queue.SimpleQueue[object] = queue.SimpleQueue()
        self._closing = weakref.finalize(self, _close_process, self.process)
        threading.Thread(
            target=_converse,
            args=(self.process, self._requests, self._responses),
            name="resaltador",
            daemon=True,
        ).start()

    def receive(self, wait_time: float) -> object:
        boundary_limit = time.perf_counter() + wait_time
        try:
            return self._responses.get(timeout=max(wait_time - GRAIN, 0.0))
        except queue.Empty:
            pass
        while True:
            try:
                return self._responses.get_nowait()
            except queue.Empty:
                if time.perf_counter() >= boundary_limit:
                    return _PAST
                time.sleep(0.001)

    def wait_until_ready(self, wait_time: float) -> bool | None:
        if not self.ready:
            notice = self.receive(wait_time)
            if notice is _PAST:
                return False
            if notice is not _READY:
                return None
            self.ready = True
        return True

    def send(self, category: str, text: str, limit: int) -> int:
        self._ident += 1
        self._requests.put(encode({"id": self._ident, "lexer": category, "texto": text, "tope": limit}))
        return self._ident

    def kill(self) -> None:
        self._closing.detach()
        with contextlib.suppress(OSError):
            self.process.kill()
        with contextlib.suppress(OSError, ValueError):
            if self.process.stdin is not None:
                self.process.stdin.close()

    def close(self) -> None:
        self._requests.put(None)
        self._closing()


class Highlighter:
    def __init__(
        self,
        order: Sequence[str] | None = None,
        *,
        launch: Callable[..., Any] = subprocess.Popen,
        startup_wait: float = STARTUP_WAIT,
    ) -> None:
        self._order = list(order) if order is not None else child_order()
        self._launch = launch
        self._startup_wait = startup_wait
        self._child: _Child | None = None
        self._ever_ready = False
        self._failed_items = 0
        self._no_load: set[str] = set()
        self._slow_loading: set[str] = set()
        self.is_off = self._order is None
        self.launched_items = 0

    def start_up(self) -> None:
        if self.is_off or self._child is not None or self._order is None:
            return
        try:
            self._child = _Child(self._order, self._launch)
        except (OSError, ValueError, subprocess.SubprocessError):
            self.is_off = True
            return
        self.launched_items += 1

    def _restore(self, *, failed_item: bool) -> None:
        if self._child is not None:
            self._child.kill()
            self._child = None
        if failed_item:
            self._failed_items += 1
            if self._failed_items >= FAILED_STARTS:
                self.is_off = True
                return
        self.start_up()

    def close(self) -> None:
        self.is_off = True
        if self._child is not None:
            self._child.close()
            self._child = None

    def process(self) -> "subprocess.Popen[bytes] | None":
        return self._child.process if self._child is not None else None

    def ready(self, wait_time: float = 0.0) -> bool:
        self.start_up()
        child = self._child
        if child is None:
            return False
        remainder = child.launched + self._startup_wait - time.monotonic()
        if not self._ever_ready:
            wait_time = max(wait_time, remainder)
        state = child.wait_until_ready(wait_time)
        if state:
            self._ever_ready = True
            self._failed_items = 0
            return True
        if state is None or wait_time >= remainder:
            self._restore(failed_item=True)
        return False

    def cards(self, category: str, text: str, *, limit: int, deadline: float, wait_time: float) -> Response:
        if category in self._no_load:
            return Response("sin")
        if self.is_off or not self.ready(wait_time):
            return NOT_ATTEMPTED
        child = self._child
        assert child is not None
        ident = child.send(category, text, limit)
        raw_value = child.receive(LOAD_WAIT)
        cost = 0.0
        if raw_value is _PAST:
            self._restore(failed_item=False)
            if category in self._slow_loading:
                self._no_load.add(category)
                return Response("sin")
            self._slow_loading.add(category)
            return NOT_ATTEMPTED
        self._slow_loading.discard(category)
        if raw_value is _LOADED:
            begun = time.perf_counter()
            raw_value = child.receive(deadline)
            cost = time.perf_counter() - begun
            if raw_value is _PAST:
                self._restore(failed_item=False)
                return Response("sin", None, deadline)
        if raw_value is _BROKEN:
            self._restore(failed_item=False)
            return Response("sin", None, cost)
        if not isinstance(raw_value, bytes):
            self._restore(failed_item=False)
            return NOT_ATTEMPTED
        cards = validate(raw_value, ident, text, limit)
        if cards is None:
            self._restore(failed_item=False)
            return Response("sin", None, cost)
        if isinstance(cards, str):
            return Response("sin", None, cost)
        return Response("ok", cards, cost)


@lru_cache(maxsize=1024)
def _kind(parts: tuple[str, ...]) -> Any:
    from pygments.token import Token

    kind = Token
    for part in parts:
        kind = getattr(kind, part)
    return kind


def validate(raw_value: bytes, ident: int, text: str, limit: int) -> list[tuple[Any, str]] | str | None:
    try:
        datum = decode(raw_value)
    except ValueError:
        return None
    if not isinstance(datum, dict) or type(datum.get("id")) is not int or datum["id"] != ident:
        return None
    state = datum.get("estado")
    if state in ("demasiadas", "error", "desconocido", "no_reconstruye"):
        return str(state)
    if state != "ok":
        return None
    kinds, indices, values = datum.get("tipos"), datum.get("t"), datum.get("v")
    if not (
        isinstance(kinds, list)
        and isinstance(indices, list)
        and isinstance(values, list)
        and len(kinds) <= MAX_KINDS
        and len(indices) == len(values) <= limit
    ):
        return None
    converted: list[Any] = []
    for parts in kinds:
        if not (
            isinstance(parts, list)
            and len(parts) <= TYPE_DEPTH
            and all(isinstance(part, str) and _PART.fullmatch(part) for part in parts)
        ):
            return None
        converted.append(_kind(tuple(parts)))
    how_many = len(converted)
    if not all(type(index) is int and 0 <= index < how_many for index in indices):
        return None
    if not all(type(value) is str for value in values) or "".join(values) != text:
        return None
    return [(converted[index], value) for index, value in zip(indices, values, strict=True)]


if __name__ == "__main__":
    raise SystemExit(main())
