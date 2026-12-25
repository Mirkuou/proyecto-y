import os

from PySide6.QtWidgets import QApplication


def test_the_qt_platform_is_fixed() -> None:
    assert os.environ["QT_QPA_PLATFORM"]


def test_qt_starts_on_requested_platform(qapp: QApplication) -> None:
    assert qapp.platformName() == os.environ["QT_QPA_PLATFORM"]
