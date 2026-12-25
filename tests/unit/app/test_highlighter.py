import json
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from pygments.lexers import get_lexer_by_name

from proyecto_y.app import highlighter
from proyecto_y.app.highlighter import (
    HEADER,
    LOADED,
    MODULE,
    PROTOCOL,
    Highlighter,
    encode,
    read_raw,
    validate,
)
from unit.app.highlighting_helpers import SLOW_MARKING, false_order, highlighters
from unit.app.process_helpers import (
    descendants,
    live,
    orphans,
    processes,
    wait_dead_people,
    windows_of,
)

DEADLINE = 0.1
MARGIN = 0.25

Factory = Callable[..., Highlighter]


@pytest.fixture
def new() -> Iterator[Factory]:
    with highlighters() as create:
        yield create


def _ask_for(one: Highlighter, category: str, text: str, **options: Any) -> highlighter.Response:
    values: dict[str, Any] = {"limit": 10_000, "deadline": DEADLINE, "wait_time": 2.0}
    values.update(options)
    return one.cards(category, text, **values)


CODES = {
    "python": ("PythonLexer", "def f(x):\n    return x + 1  # uno\n\nclass A: pass\n"),
    "bash": ("BashLexer", 'for f in *.txt; do\n  echo "$f" | wc -l\ndone\n'),
    "c": ("CLexer", '#include <stdio.h>\nint main(void) { return printf("%d", 1); }\n'),
    "yaml": ("YamlLexer", "clave: valor\nlista:\n  - uno\n  - 2\n"),
}


@pytest.mark.parametrize("language_name", list(CODES))
def test_child_provides_pygments_tokens(language_name: str, new: Factory) -> None:
    category, code = CODES[language_name]
    in_thread = list(get_lexer_by_name(language_name, stripnl=False, stripall=False, ensurenl=False).get_tokens(code))

    response = _ask_for(new(), category, code)

    assert response.state == "ok"
    assert response.cards == in_thread


def test_child_answers_unknown_to_excluded_or_non_pygments_lexer(
    new: Factory,
) -> None:
    one = new()

    assert _ask_for(one, "HttpLexer", "GET / HTTP/1.1\n").state == "sin"
    assert _ask_for(one, "NoExisteLexer", "x").state == "sin"
    assert _ask_for(one, "PythonLexer", "x = 1\n").state == "ok"


_SEARCH_OTHER_LEXER = (
    "get_lexer_by_name",
    "get_lexer_for_mimetype",
    "get_lexer_for_filename",
    "guess_lexer",
    "guess_lexer_for_filename",
    "find_lexer_class",
    "find_lexer_class_by_name",
    "find_lexer_class_for_filename",
    "find_plugin_lexers",
    "load_lexer_from_file",
)


def test_modules_searching_for_another_lexer_are_reviewed() -> None:
    import ast

    import pygments.lexers
    from pygments.lexers import LEXERS

    folder = Path(pygments.lexers.__file__).parent
    modules = {row[0] for row in LEXERS.values()}
    seeking: set[str] = set()
    for module in modules:
        tree = ast.parse((folder / f"{module.rsplit('.', 1)[-1]}.py").read_text("utf-8"))
        names = {
            node.id if isinstance(node, ast.Name) else node.attr
            for node in ast.walk(tree)
            if isinstance(node, ast.Name | ast.Attribute)
        }
        if names & set(_SEARCH_OTHER_LEXER):
            seeking.add(module.rsplit(".", 1)[-1])

    assert seeking == {"arturo", "markup", "mime", "sql", "textfmts"}
    assert set(LEXERS) >= highlighter.EXCLUDED


@pytest.mark.parametrize(
    ("category", "option"),
    [
        ("MarkdownLexer", "handlecodeblocks"),
        ("RstLexer", "handlecodeblocks"),
        ("TiddlyWiki5Lexer", "handlecodeblocks"),
        ("ArturoLexer", "handle_annotateds"),
    ],
)
def test_those_who_lex_internal_code_do_not_seek_another_lexer(category: str, option: str) -> None:
    assert getattr(highlighter.instance(category), option) is False


def test_message_is_header_with_length_and_json_placeholders() -> None:
    datum = {"texto": "a\ud800b😀"}
    raw_value = encode(datum)

    assert HEADER.unpack(raw_value[: HEADER.size]) == (len(raw_value) - HEADER.size,)
    assert json.loads(raw_value[HEADER.size :].decode("utf-8", "surrogatepass")) == datum


def test_child_launches_isolated_without_window_and_error_free(new: Factory) -> None:
    seen: list[tuple[list[str], dict[str, Any]]] = []

    def spy(order: list[str], **kwargs: Any) -> subprocess.Popen[bytes]:
        seen.append((order, kwargs))
        return subprocess.Popen(order, **kwargs)

    one = Highlighter(launch=spy)
    try:
        assert one.ready(5.0)
    finally:
        one.close()

    ((order, kwargs),) = seen
    assert order == [sys.executable, "-I", "-m", MODULE]
    assert kwargs["creationflags"] & subprocess.CREATE_NO_WINDOW
    assert kwargs["stdin"] == subprocess.PIPE
    assert kwargs["stdout"] == subprocess.PIPE
    assert kwargs["stderr"] == subprocess.DEVNULL


def test_child_has_no_window(new: Factory) -> None:
    one = new()
    assert _ask_for(one, "PythonLexer", "x = 1\n").state == "ok"
    process = one.process()
    assert process is not None
    tree = {process.pid} | descendants(process.pid)

    assert len(tree) >= 2
    assert windows_of(tree) == []


_AUDITED_SCRIPT = r"""
import json
import runpy
import sys

seen = {"abiertos": [], "importados": [], "otros": []}
PELIGROSOS = ("socket.", "subprocess.", "os.system", "os.exec", "os.spawn", "os.posix_spawn",
              "os.startfile", "urllib.", "http.", "ftplib.", "smtplib.", "ctypes.",
              "winreg.", "os.remove", "os.rename", "shutil.")


def gancho(event, args):
    if event == "open":
        path = str(args[0])
        if not path.endswith((".py", ".pyc", ".pyd")):
            seen["abiertos"].append(path)
    elif event == "import":
        seen["importados"].append(args[0])
    elif event.startswith(PELIGROSOS):
        seen["otros"].append(event)


sys.addaudithook(gancho)
try:
    runpy.run_module("proyecto_y.app.highlighter", run_name="__main__")
except SystemExit:
    pass
sys.stderr.write(json.dumps(seen))
"""


def test_child_only_tokenizes_without_opening_files_network_or_importing_project() -> None:
    requests = [
        ("MarkdownLexer", "# t\n\n```python\nimport os\n```\n"),
        ("RstLexer", ".. code-block:: python\n\n   import os\n"),
        ("ArturoLexer", "x: {!python import os}\n"),
        ("PythonLexer", "import os\n"),
        ("HttpLexer", "GET / HTTP/1.1\nContent-Type: application/json\n\n{}\n"),
    ]
    entry = b"".join(
        encode({"id": n, "lexer": category, "texto": text, "tope": 10_000})
        for n, (category, text) in enumerate(requests)
    )

    result = subprocess.run(
        [sys.executable, "-I", "-c", _AUDITED_SCRIPT],
        input=entry,
        capture_output=True,
        timeout=60,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )

    seen = json.loads(result.stderr)
    assert seen["abiertos"] == []
    assert seen["otros"] == []
    unproject = {name for name in seen["importados"] if name.startswith("proyecto_y")}
    assert unproject == {"proyecto_y", "proyecto_y.app"}
    assert not [n for n in seen["importados"] if n.startswith(("PySide6", "shiboken6"))]
    output = result.stdout
    messages: list[bytes] = []
    while output:
        (length,) = HEADER.unpack(output[: HEADER.size])
        messages.append(output[HEADER.size : HEADER.size + length])
        output = output[HEADER.size + length :]
    assert json.loads(messages[0]) == {"listo": PROTOCOL}
    assert messages.count(LOADED) == 4
    assert json.loads(messages[-1]) == {"id": 4, "estado": "desconocido"}


@pytest.mark.parametrize("mode", ["duerme", "gira"])
def test_an_overdue_block_kills_the_child_and_spawns_another_without_waiting(mode: str, new: Factory) -> None:
    one = new(false_order(mode))
    assert _ask_for(one, "PythonLexer", "x = 1\n").state == "ok"
    old = one.process()
    assert old is not None
    tree = {old.pid} | descendants(old.pid)

    begun = time.perf_counter()
    response = _ask_for(one, "PythonLexer", f"x = '{SLOW_MARKING}'\n")
    took = time.perf_counter() - begun

    assert response.state == "sin"
    assert response.cost == DEADLINE
    assert took < DEADLINE + MARGIN
    assert wait_dead_people(tree) == set()
    assert one.launched_items == 2
    new_child = one.process()
    assert new_child is not None
    assert new_child.pid != old.pid


def test_after_killing_it_next_block_has_colors_with_another_child(new: Factory) -> None:
    one = new(false_order("gira"))
    assert _ask_for(one, "PythonLexer", f"x = '{SLOW_MARKING}'\n").state == "sin"

    assert one.ready(5.0)
    response = _ask_for(one, "PythonLexer", "x = 1\n")

    assert response.state == "ok"
    assert one.launched_items == 2


def test_load_lexer_does_not_spend_block_deadline(new: Factory) -> None:
    one = new(false_order("carga-lenta", "0.3"))

    response = _ask_for(one, "PythonLexer", "x = 1\n")

    assert response.state == "ok"
    assert response.cost < DEADLINE


def test_lexer_that_does_not_load_on_time_is_left_for_second(new: Factory, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(highlighter, "LOAD_WAIT", 0.2)
    one = new(false_order("carga-lenta", "5"))

    assert _ask_for(one, "PythonLexer", "x = 1\n").state == "no_intentado"
    assert _ask_for(one, "PythonLexer", "y = 2\n").state == "sin"
    begun = time.perf_counter()
    assert _ask_for(one, "PythonLexer", "z = 3\n").state == "sin"

    assert time.perf_counter() - begun < 0.05
    assert one.launched_items == 3


def test_child_warms_up_lexer_on_load() -> None:
    script = (
        "from pygments.lexers.matlab import MatlabLexer\n"
        "from proyecto_y.app import highlighter\n"
        "highlighter.instance('MatlabSessionLexer')\n"
        "print('_tokens' in vars(MatlabLexer))\n"
    )

    output = subprocess.run(
        [sys.executable, "-I", "-c", script],
        capture_output=True,
        text=True,
        timeout=60,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )

    assert output.stdout.strip() == "True"


@pytest.mark.parametrize(
    ("category", "text"),
    [
        ("BashSessionLexer", "$ ls -l\ntotal 0"),
        ("PythonConsoleLexer", ">>> x = 1\n>>> x"),
        ("LiterateHaskellLexer", "> f x = x + 1"),
        ("RobotFrameworkLexer", "*** Settings ***"),
        ("SassLexer", ".a\n  color: red"),
        ("HamlLexer", "%p hola"),
        ("PythonLexer", "x = 1"),
        ("PythonLexer", "x = 1\n"),
        ("PythonLexer", ""),
    ],
)
def test_no_line_break_at_end_also_has_cards(category: str, text: str, new: Factory) -> None:
    one = new()

    response = _ask_for(one, category, text)

    assert response.state == "ok"
    assert response.cards is not None
    assert "".join(value for _kind, value in response.cards) == text
    assert one.launched_items == 1


@pytest.mark.parametrize(
    ("category", "text"),
    [("PythonLexer", "﻿x = 1"), ("RobotFrameworkLexer", "a\tb\n\tc")],
    ids=["bom-delante", "tabuladores-de-robot"],
)
def test_what_pygments_normalizes_does_not_reconstruct_and_child_says_it(
    category: str, text: str, new: Factory
) -> None:
    one = new()

    assert _ask_for(one, category, text).state == "sin"
    assert _ask_for(one, "PythonLexer", "x = 1").state == "ok"
    assert one.launched_items == 1


def test_cards_that_do_not_reconstruct_the_text_are_a_decision(new: Factory) -> None:
    one = new(false_order("no-reconstruye-dicho"))

    assert _ask_for(one, "PythonLexer", "x = 1\n").state == "sin"
    assert one.launched_items == 1


def test_more_tokens_than_the_limit_is_a_decision_and_does_not_restore_the_child(new: Factory) -> None:
    one = new()

    response = _ask_for(one, "PythonLexer", "x = 1\ny = 2\n", limit=3)

    assert response.state == "sin"
    assert one.launched_items == 1


def test_first_use_waits_for_child_even_if_block_has_no_time(new: Factory) -> None:
    one = new(false_order("arranca-lento", "0.5"))

    response = _ask_for(one, "PythonLexer", "x = 1\n", wait_time=0.0)

    assert response.state == "ok"


def test_after_first_use_does_not_wait_for_more_than_requested(new: Factory) -> None:
    one = new(false_order("gira"))
    assert _ask_for(one, "PythonLexer", f"x = '{SLOW_MARKING}'\n").state == "sin"

    begun = time.perf_counter()
    response = _ask_for(one, "PythonLexer", "x = 1\n", wait_time=0.0)

    assert response.state == "no_intentado"
    assert time.perf_counter() - begun < 0.05


def test_release_highlighter_without_closing_closes_child() -> None:
    import gc

    one = Highlighter()
    assert one.ready(5.0)
    process = one.process()
    assert process is not None
    tree = {process.pid} | descendants(process.pid)

    del one
    gc.collect()

    assert wait_dead_people(tree) == set()


def test_no_executable_highlighting_shuts_off_without_trying_anything(new: Factory, tmp_path: Path) -> None:
    one = new([str(tmp_path / "no-existe.exe"), "-I", "-m", MODULE])

    response = _ask_for(one, "PythonLexer", "x = 1\n")

    assert response.state == "no_intentado"
    assert one.is_off
    assert one.launched_items == 0


def test_without_order_no_launch_anything(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "frozen", True, raising=False)

    one = Highlighter()

    assert one.is_off
    assert _ask_for(one, "PythonLexer", "x = 1\n").state == "no_intentado"


@pytest.mark.parametrize("mode", ["muere", "mudo"])
def test_a_child_that_does_not_start_shuts_down_highlighting_on_the_third_attempt(mode: str, new: Factory) -> None:
    one = new(false_order(mode), startup_wait=0.5)

    responses = [_ask_for(one, "PythonLexer", "x = 1\n", wait_time=0.0) for _ in range(6)]

    assert {response.state for response in responses} == {"no_intentado"}
    assert one.is_off
    assert one.launched_items == 3


def test_close_closes_the_child_and_its_interpreter_and_does_not_spawn_another(new: Factory) -> None:
    one = new()
    assert one.ready(5.0)
    process = one.process()
    assert process is not None
    tree = {process.pid} | descendants(process.pid)

    one.close()

    assert wait_dead_people(tree) == set()
    assert process.returncode == 0
    assert _ask_for(one, "PythonLexer", "x = 1\n").state == "no_intentado"
    assert one.launched_items == 1


_PARENT_SCRIPT = r"""
import json
import sys
import time

from proyecto_y.app.highlighter import Highlighter

one = Highlighter()
assert one.ready(10.0)
print(json.dumps(one.process().pid), flush=True)
if sys.argv[1] == "espera":
    time.sleep(60)
"""


@pytest.mark.parametrize("how", ["lo-matan", "sale-sin-cerrar"])
def test_if_parent_leaves_child_leaves_with_it(how: str) -> None:
    before = {pid for pid, _parent, _exe in processes()}
    parent = subprocess.Popen(
        [sys.executable, "-I", "-c", _PARENT_SCRIPT, "espera" if how == "lo-matan" else "sale"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    try:
        assert parent.stdout is not None
        child = json.loads(parent.stdout.readline())
        tree = {child} | descendants(child)
        assert all(live(pid) for pid in tree) or how == "sale-sin-cerrar"
        if how == "lo-matan":
            parent.kill()
        parent.wait(30)
    finally:
        parent.kill()

    assert wait_dead_people(tree) == set()
    assert orphans(child, before) == set()


BROKEN_ITEMS = [
    "no-es-json",
    "anidada",
    "otra-peticion",
    "id-de-verdad",
    "no-reconstruye",
    "tipo-en-minuscula",
    "tipo-demasiado-hondo",
    "tipo-no-lista",
    "indice-fuera",
    "indice-negativo",
    "valor-no-texto",
    "de-mas",
    "listas-desparejas",
    "estado-raro",
    "no-es-un-objeto",
    "enorme",
]


@pytest.mark.parametrize("mode", BROKEN_ITEMS)
def test_a_broken_or_fake_response_is_discarded_and_the_child_is_restored(mode: str, new: Factory) -> None:
    one = new(false_order(mode))

    response = _ask_for(one, "PythonLexer", "x = 1\n", limit=5)

    assert response.state == "sin"
    assert response.cards is None
    assert one.launched_items == 2


def test_well_crafted_fake_response_accepted_as_is(new: Factory) -> None:
    one = new(false_order("buena"))

    response = _ask_for(one, "PythonLexer", "x = 1\n")

    assert response.state == "ok"
    assert response.cards is not None
    assert [value for _kind, value in response.cards] == ["x = 1\n"]
    assert one.launched_items == 1


def test_a_lexer_error_is_a_decision_and_does_not_restore_the_child(new: Factory) -> None:
    one = new(false_order("error"))

    assert _ask_for(one, "PythonLexer", "x = 1\n").state == "sin"
    assert one.launched_items == 1


def test_read_does_not_read_a_header_that_promises_too_much() -> None:
    import io

    stream = io.BytesIO(HEADER.pack(highlighter.MAX_MESSAGE + 1) + b"x" * 10)

    with pytest.raises(highlighter.BrokenMessage):
        read_raw(stream)
    assert stream.tell() == HEADER.size


def test_check_tokens_have_pygments_types() -> None:
    from pygments.token import Token

    raw_value = json.dumps(
        {"id": 3, "estado": "ok", "tipos": [["Keyword"], ["Literal", "String", "Doc"]], "t": [0, 1],
         "v": ["def", " x"]}
    ).encode()  # fmt: skip

    assert validate(raw_value, 3, "def x", 10) == [
        (Token.Keyword, "def"),
        (Token.Literal.String.Doc, " x"),
    ]
    assert validate(raw_value, 4, "def x", 10) is None
    assert validate(raw_value, 3, "def y", 10) is None
    assert validate(raw_value, 3, "def x", 1) is None
