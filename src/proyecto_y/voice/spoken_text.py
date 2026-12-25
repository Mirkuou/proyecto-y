import re
import unicodedata

_CLOSED_BLOCK = re.compile(r"```.*?```", re.DOTALL)
_OPEN_BLOCK = re.compile(r"```.*\Z", re.DOTALL)
_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_URL = re.compile(r"https?://\S+")
_TABLE = re.compile(r"^\s*\|.*$", re.MULTILINE)
_HEADER = re.compile(r"^\s{0,3}#{1,6}\s*", re.MULTILINE)
_BULLET = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+", re.MULTILINE)
_CITATION = re.compile(r"^\s*>\s?", re.MULTILINE)
_INTERNAL_UNDERSCORE = re.compile(r"(?<=\w)_+(?=\w)")
_EMPHASIS = re.compile(r"(\*{1,3}|_{1,3}|`)")

_SYMBOL_CATEGORIES = {"So", "Sk", "Cs"}
_EMOJI_MARKS = {"\ufe0f", "\u200d"}


def _remove_symbols(text: str) -> str:
    result: list[str] = []
    for c in text:
        if c in _EMOJI_MARKS or unicodedata.category(c) in _SYMBOL_CATEGORIES:
            if result and result[-1] == " ":
                result.pop()
            continue
        result.append(c)
    return "".join(result)


def for_speaking(text: str) -> str:
    text = _CLOSED_BLOCK.sub(" ", text)
    text = _OPEN_BLOCK.sub(" ", text)
    text = _IMAGE.sub(" ", text)
    text = _LINK.sub(r"\1", text)
    text = _URL.sub(" ", text)
    text = _TABLE.sub(" ", text)
    text = _HEADER.sub("", text)
    text = _BULLET.sub("", text)
    text = _CITATION.sub("", text)
    text = _INTERNAL_UNDERSCORE.sub(" ", text)
    text = _EMPHASIS.sub("", text)
    text = _remove_symbols(text)
    return re.sub(r"\s+", " ", text).strip()
