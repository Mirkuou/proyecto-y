import contextlib
import subprocess
import sys
from collections.abc import Callable, Iterator
from typing import Any

from proyecto_y.app import highlighter
from proyecto_y.app.highlighter import Highlighter, Response
from unit.app.process_helpers import orphans, processes, wait_dead_people


@contextlib.contextmanager
def highlighters() -> Iterator[Callable[..., Highlighter]]:
    before = {pid for pid, _parent, _exe in processes()}
    launched_items: list[subprocess.Popen[bytes]] = []
    created: list[Highlighter] = []

    def launch(*args: Any, **kwargs: Any) -> subprocess.Popen[bytes]:
        process: subprocess.Popen[bytes] = subprocess.Popen(*args, **kwargs)
        launched_items.append(process)
        return process

    def create(order: list[str] | None = None, **options: Any) -> Highlighter:
        one = Highlighter(order, launch=launch, **options)
        created.append(one)
        return one

    yield create
    for one in created:
        one.close()
    pids = {process.pid for process in launched_items}
    assert wait_dead_people(pids) == set()
    assert all(orphans(pid, before) == set() for pid in pids)


SLOW_MARKING = "LENTO"

FAKE_SCRIPT = r"""
import json
import sys
import time

from proyecto_y.app import highlighter as r

mode = sys.argv[1]
if mode in ("duerme", "gira"):
    original = r.tokenize

    def tokenize(lexer, text, limit):
        if "LENTO" in text:
            if mode == "duerme":
                time.sleep(60)
            while True:
                pass
        return original(lexer, text, limit)

    r.tokenize = tokenize
    raise SystemExit(r.main())
if mode == "carga-lenta":
    original = r.instance

    def instance(category):
        time.sleep(float(sys.argv[2]))
        return original(category)

    r.instance = instance
    raise SystemExit(r.main())
if mode == "arranca-lento":
    time.sleep(float(sys.argv[2]))
    raise SystemExit(r.main())
if mode == "muere":
    raise SystemExit(3)
if mode == "mudo":
    time.sleep(60)
    raise SystemExit(0)

output = sys.stdout.buffer
entry = sys.stdin.buffer
output.write(r.encode({"listo": r.PROTOCOL}))
output.flush()
while (raw_value := r.read_raw(entry)) is not None:
    http_request = json.loads(raw_value)
    ident, text, limit = http_request["id"], http_request["texto"], http_request["tope"]
    good = {"id": ident, "estado": "ok", "tipos": [["Keyword"]], "t": [0], "v": [text]}
    responses = {
        "buena": good,
        "no-es-json": b"\xff\x00 no es json",
        "anidada": b"[" * 100000 + b"]" * 100000,
        "otra-peticion": {**good, "id": ident + 1},
        "id-de-verdad": {**good, "id": True},
        "no-reconstruye": {**good, "v": [text + "x"]},
        "tipo-en-minuscula": {**good, "tipos": [["keyword"]]},
        "tipo-demasiado-hondo": {**good, "tipos": [["Name"] * 9]},
        "tipo-no-lista": {**good, "tipos": ["Keyword"]},
        "indice-fuera": {**good, "t": [1]},
        "indice-negativo": {**good, "t": [-1]},
        "valor-no-texto": {**good, "v": [1]},
        "de-mas": {**good, "t": [0] * (limit + 1), "v": [text] + [""] * limit},
        "listas-desparejas": {**good, "t": [0, 0]},
        "estado-raro": {"id": ident, "estado": "raro"},
        "no-es-un-objeto": [ident],
        "error": {"id": ident, "estado": "error"},
        "no-reconstruye-dicho": {"id": ident, "estado": "no_reconstruye"},
    }
    output.write(r.HEADER.pack(len(r.LOADED)) + r.LOADED)
    if mode == "enorme":
        output.write(r.HEADER.pack(r.MAX_MESSAGE + 1))
        output.flush()
        time.sleep(60)
    response = responses[mode]
    body = response if isinstance(response, bytes) else json.dumps(response).encode()
    output.write(r.HEADER.pack(len(body)) + body)
    output.flush()
"""


def false_order(mode: str, *extra: str) -> list[str]:
    return [sys.executable, "-I", "-c", FAKE_SCRIPT, mode, *extra]


class FakeHighlighter:
    def __init__(self, cost: float = 0.0) -> None:
        self.cost = cost
        self.ready = True
        self.requested_items: list[tuple[str, float]] = []

    def cards(self, category: str, text: str, *, limit: int, deadline: float, wait_time: float) -> Response:
        if not self.ready:
            return highlighter.NOT_ATTEMPTED
        self.requested_items.append((category, deadline))
        if self.cost > deadline:
            return Response("sin", None, deadline)
        cards: list[tuple[Any, str]] = list(highlighter.instance(category).get_tokens(text))
        if len(cards) > limit:
            return Response("sin", None, self.cost)
        return Response("ok", cards, self.cost)


def opener_and_filler(opener: str, filler: str, times: int) -> str:
    return opener + filler * times


def chain_of_inverted_bars(times: int) -> str:
    return opener_and_filler('"', "\\", times)


def asterisk_and_dots(times: int) -> str:
    return opener_and_filler("*", ".", times)


def heredoc_unclosed(times: int) -> str:
    return opener_and_filler("<<", "a", times)
