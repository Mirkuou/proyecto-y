from PySide6.QtGui import QTextBlock, QTextBlockFormat, QTextFormat

_KINDS = QTextBlockFormat.LineHeightTypes


def inherited(block: QTextBlock) -> bool:
    fmt = block.blockFormat()
    return (
        block.textList() is not None
        or fmt.headingLevel() != 0
        or fmt.nonBreakableLines()
        or fmt.lineHeightType() == _KINDS.ProportionalHeight.value
        or (fmt.lineHeightType() == _KINDS.FixedHeight.value and fmt.lineHeight() == 0)
        or fmt.intProperty(QTextFormat.Property.BlockQuoteLevel) != 0
    )
