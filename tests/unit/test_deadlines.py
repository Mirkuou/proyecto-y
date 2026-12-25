import pytest


def test_outside_documents_does_not_inherit_deadline(request: pytest.FixtureRequest) -> None:
    assert request.node.get_closest_marker("timeout") is None


def test_there_is_a_general_deadline_for_final_resort(request: pytest.FixtureRequest) -> None:
    assert float(request.config.getini("timeout")) == 60
