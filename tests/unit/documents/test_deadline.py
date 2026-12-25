from pathlib import Path

import pytest

from unit.documents import conftest
from unit.documents.conftest import DEADLINE


def test_tests_for_this_folder_have_deadline(request: pytest.FixtureRequest) -> None:
    mark = request.node.get_closest_marker("timeout")
    assert mark is not None
    assert mark.args == (DEADLINE,) == (30,)


class _Item:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.marks: list[pytest.MarkDecorator] = []

    def add_marker(self, mark: pytest.MarkDecorator) -> None:
        self.marks.append(mark)


def test_the_hook_only_marks_items_in_this_folder() -> None:
    folder = Path(conftest.__file__).resolve().parent
    inside = _Item(folder / "test_chunking.py")
    below = _Item(folder / "sub" / "test_algo.py")
    outside = _Item(folder.parent / "app" / "test_main_window.py")
    neighbor = _Item(folder.parent / "documents_bis" / "test_x.py")

    conftest.pytest_collection_modifyitems([inside, below, outside, neighbor])  # type: ignore[list-item]

    assert [m.mark.args for m in inside.marks] == [(DEADLINE,)]
    assert [m.mark.args for m in below.marks] == [(DEADLINE,)]
    assert outside.marks == []
    assert neighbor.marks == []
