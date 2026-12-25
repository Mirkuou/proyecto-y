"""Parte la respuesta en frases para leerla en voz alta."""

import re
from bisect import bisect_right

LIMIT = 250

_CLOSING = re.compile(r"(?<=[.!?…:])\s+")
_ABBREVIATIONS = ("Sr.", "Sra.", "Dr.", "Dra.", "p. ej.", "etc.", "núm.", "pág.")
_FIGURE = re.compile(r"\d\.\d")
_NUMBERED_MARKER = re.compile(r"\s*\d{1,2}\.")
_LIST_LINE = re.compile(r"^(?:[-*+]\s|\d{1,2}[.)]\s|#)")
_FENCE = re.compile(r"```")


class Segmenter:
    def __init__(self) -> None:
        self._rest = ""
        self._in_code = False

    def feed(self, delta: str) -> list[str]:
        self._rest += delta
        sentences: list[str] = []
        while True:
            cut = self._next_cut()
            if cut is None:
                break
            sentence, self._rest = self._rest[:cut].strip(), self._rest[cut:]
            if sentence:
                if sentence.count("```") % 2 == 1:
                    self._in_code = not self._in_code
                sentences.append(sentence)
        return sentences

    def empty_out(self) -> str | None:
        rest, self._rest = self._rest.strip(), ""
        self._in_code = False
        return rest or None

    def _next_cut(self) -> int | None:
        text = self._rest
        fences = [m.start() for m in _FENCE.finditer(text)]
        if "\n\n" in text:
            end = text.index("\n\n")
            if not self._in_code_until(end, fences):
                return end + 2
        for m in _CLOSING.finditer(text):
            end = m.start()
            if self._in_code_until(end, fences):
                continue
            if self._is_digit(text, end):
                continue
            if self._is_abbreviation(text, end):
                continue
            if self._is_list_marker(text, end):
                continue
            return m.end()
        line_cut = self._list_line_cut(text, fences)
        if line_cut is not None:
            return line_cut
        if len(text) > LIMIT:
            white = text.rfind(" ", 0, LIMIT)
            cut = white + 1 if white > 0 else LIMIT
            if not self._in_code_until(cut, fences):
                return cut
        return None

    def _in_code_until(self, index: int, fences: list[int] | None = None) -> bool:
        if fences is None:
            fences = [m.start() for m in _FENCE.finditer(self._rest)]
        account = bisect_right(fences, index - 3)
        return (account % 2 == 1) != self._in_code

    def _is_digit(self, text: str, end: int) -> bool:
        if end < 1:
            return False
        before = text[end - 2] if end >= 2 else ""
        following = end
        while following < len(text) and text[following].isspace():
            following += 1
        after = text[following] if following < len(text) else ""
        return bool(_FIGURE.fullmatch(before + text[end - 1] + after))

    def _is_abbreviation(self, text: str, end: int) -> bool:
        for a in _ABBREVIATIONS:
            k = a.find(".")
            while k != -1:
                beginning = end - 1 - k
                final = beginning + len(a)
                if beginning >= 0 and final <= len(text) and text[beginning:final] == a:
                    return True
                k = a.find(".", k + 1)
        return False

    def _line_start(self, text: str, index: int) -> int:
        jump = text.rfind("\n", 0, index)
        return jump + 1 if jump != -1 else 0

    def _is_list_marker(self, text: str, end: int) -> bool:
        beginning = self._line_start(text, end)
        return bool(_NUMBERED_MARKER.fullmatch(text[beginning:end]))

    def _list_line_cut(self, text: str, fences: list[int]) -> int | None:
        pos = text.find("\n")
        while pos != -1:
            if text[pos : pos + 2] != "\n\n" and not self._in_code_until(pos, fences):
                line = text[:pos].lstrip()
                if _LIST_LINE.match(line):
                    return pos + 1
            pos = text.find("\n", pos + 1)
        return None
