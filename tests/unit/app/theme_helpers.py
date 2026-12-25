from pathlib import Path
from typing import cast

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QImage, QTextCursor, QTextDocument
from PySide6.QtWidgets import QApplication

from proyecto_y.app.theme import ImageCopies, Schemes, ThemeManager, builtin_themes
from proyecto_y.appearance import Variant

BROKEN = "QLabel { color: red; }\nQPushButton { color: blue; "


def write_theme(
    root: Path,
    ident: str,
    light: str | None = None,
    dark: str | None = None,
    *,
    name: str | None = None,
) -> Path:
    folder = root / ident
    folder.mkdir(parents=True, exist_ok=True)
    header = f"/* tema: {name} · version: 1 */\n" if name else ""
    for file, text in (("claro.qss", light), ("oscuro.qss", dark)):
        if text is not None:
            (folder / file).write_text(header + text, encoding="utf-8", newline="\n")
    return folder


def image(path: Path, fmt: str = "PNG") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    painting = QImage(2, 2, QImage.Format.Format_RGB32)
    painting.fill(QColor("#336699"))
    assert painting.save(str(path), fmt)
    return path


class FakeSchemes(Schemes):
    def __init__(self, registry: list[str]) -> None:
        super().__init__()
        self.system = Variant.LIGHT
        self.registry = registry

    def from_system(self) -> Variant:
        return self.system

    def ask_for(self, variant: Variant) -> None:
        self.registry.append(f"pedir:{variant}")

    def release(self) -> None:
        self.registry.append("soltar")


def sample_manager(
    tmp_path: Path,
    *,
    builtin_root: Path | None = None,
    base: str | None = None,
    registry: list[str] | None = None,
    schemes: FakeSchemes | None = None,
) -> ThemeManager:
    return ThemeManager(
        cast("QApplication", QApplication.instance()),
        builtin_root=builtin_root if builtin_root is not None else builtin_themes(),
        user=tmp_path / "usuario",
        preference=tmp_path / "interfaz.toml",
        schemes=(schemes if schemes is not None else FakeSchemes(registry if registry is not None else [])),
        base=base,
        copies=ImageCopies(tmp_path),
    )


def schemes_of(manager: ThemeManager) -> FakeSchemes:
    schemes = manager._schemes
    assert isinstance(schemes, FakeSchemes)
    return schemes


def document_colors(document: QTextDocument) -> set[str]:
    seen: set[str] = set()
    block = document.begin()
    while block.isValid():
        iterator = block.begin()
        while not iterator.atEnd():
            fmt = iterator.fragment().charFormat()
            for brush in (fmt.foreground(), fmt.background()):
                if brush.style() != Qt.BrushStyle.NoBrush:
                    seen.add(brush.color().name())
            iterator += 1
        table = QTextCursor(block).currentTable()
        if table is not None:
            for row in range(table.rows()):
                for column in range(table.columns()):
                    cell = table.cellAt(row, column).format().toTableCellFormat()
                    seen.add(cell.bottomBorderBrush().color().name())
                    seen.add(cell.background().color().name())
        block = block.next()
    return seen
