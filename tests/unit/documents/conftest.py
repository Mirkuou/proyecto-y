from pathlib import Path

import pytest

DEADLINE = 30
FOLDER = Path(__file__).resolve().parent


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    for item in items:
        if item.path.resolve().is_relative_to(FOLDER):
            item.add_marker(pytest.mark.timeout(DEADLINE))
