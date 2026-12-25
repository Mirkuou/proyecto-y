"""Primera revisión: patrones y dígitos de control."""

import re
from collections.abc import Sequence
from dataclasses import dataclass

BUILTIN_TYPES = ("dni", "nie", "iban", "tarjeta")

DNI_LETTERS = "TRWAGMYFPDXBNJZSQVHLCKE"

EXCERPT_RADIUS = 40


@dataclass(frozen=True, slots=True)
class Mark:
    kind: str
    hidden_datum: str
    excerpt: str
    reason: str
    action: str = "preguntar"
    message_index: int = -1


def cover(datum: str) -> str:
    if len(datum) <= 4:
        return "***"
    visible_items = min(5, len(datum) - 4)
    return f"{datum[:visible_items]}***{datum[-1]}"


def excerpt(
    text: str,
    beginning: int,
    end: int,
    other_spans: Sequence[tuple[int, int]] = (),
) -> str:
    spans = sorted({(beginning, end), *other_spans})
    start_v = max(0, beginning - EXCERPT_RADIUS)
    end_v = min(len(text), end + EXCERPT_RADIUS)
    for s, e in spans:
        if s < start_v < e:
            start_v = s
        if s < end_v < e:
            end_v = e

    parts = ["…" if start_v > 0 else ""]
    cursor = start_v
    for s, e in spans:
        if e <= cursor or s >= end_v:
            continue
        if s > cursor:
            parts.append(text[cursor:s])
        parts.append(cover(text[max(s, cursor) : e]))
        cursor = e
    parts.append(text[cursor:end_v])
    parts.append("…" if end_v < len(text) else "")
    return "".join(parts).replace("\n", " ")


def valid_dni(number: str, letter: str) -> bool:
    return DNI_LETTERS[int(number) % 23] == letter.upper()


_NIE_PREFIXES = {"X": "0", "Y": "1", "Z": "2"}


def valid_nie(initial: str, number: str, letter: str) -> bool:
    prefix = _NIE_PREFIXES.get(initial.upper())
    if prefix is None:
        return False
    return valid_dni(prefix + number, letter)


def _well_formed_iban(clean_text: str) -> bool:
    return (
        15 <= len(clean_text) <= 34
        and clean_text.isascii()
        and clean_text[:2].isalpha()
        and clean_text[2:4].isdigit()
        and clean_text[4:].isalnum()
    )


def valid_iban(iban: str) -> bool:
    clean_text = iban.replace(" ", "").upper()
    if not _well_formed_iban(clean_text):
        return False
    reordered = clean_text[4:] + clean_text[:4]
    try:
        digits = "".join(str(int(character, 36)) for character in reordered)
    except ValueError:
        return False
    return int(digits) % 97 == 1


def valid_luhn(digits: str) -> bool:
    if not digits.isdigit() or not digits.isascii():
        return False
    total = 0
    for position, character in enumerate(reversed(digits)):
        n = int(character)
        if position % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


_DNI_RE = re.compile(r"(?<![0-9A-Za-z])(\d{8})([A-Za-z])(?![0-9A-Za-z])")
_NIE_RE = re.compile(r"(?<![0-9A-Za-z])([XYZxyz])(\d{7})([A-Za-z])(?![0-9A-Za-z])")
_IBAN_RE = re.compile(r"(?<![0-9A-Za-z])([A-Za-z]{2}\d{2}(?: ?[0-9A-Za-z]{1,4}){3,12})")
_CARD_RE = re.compile(r"(?<!\d)([3-6](?:[ -]?\d){12,18})(?!\d)")
_PHONE_RE = re.compile(r"(?<!\d)(?:\+?\d[ .\-]?){9,14}(?!\d)")
# Longitudes acotadas: sin ellas, un texto largo congelaba la revisión.
_EMAIL_RE = re.compile(r"(?<![\w.+-])[\w.+-]{1,64}@[\w-]{1,63}(?:\.[\w-]{1,63})+")

_DEFAULT_ACTIONS = dict.fromkeys(BUILTIN_TYPES, "preguntar")

_MIN_IBAN_LENGTH = 15
_MAX_IBAN_LENGTH = 34


def _block_cuts(raw: str) -> list[int]:
    cuts: list[int] = []
    length = 0
    for block in raw.split(" "):
        length += len(block)
        cuts.append(length)
    return cuts


def _end_of_prefix(raw: str, length: int) -> int:
    counted = 0
    for position, character in enumerate(raw):
        if character != " ":
            counted += 1
            if counted == length:
                return position + 1
    return len(raw)


def _iban_from_candidate(raw: str) -> int | None:
    normalized = raw.replace(" ", "")
    cuts = [cut for cut in _block_cuts(raw) if _MIN_IBAN_LENGTH <= cut <= _MAX_IBAN_LENGTH]
    for length in sorted(cuts, reverse=True):
        if valid_iban(normalized[:length]):
            return _end_of_prefix(raw, length)
    return None


def findings(text: str) -> list[tuple[str, int, int, str]]:
    findings: list[tuple[str, int, int, str]] = []

    for m in _DNI_RE.finditer(text):
        if valid_dni(m.group(1), m.group(2)):
            findings.append(("dni", m.start(), m.end(), "patron DNI (letra de control valida)"))
    for m in _NIE_RE.finditer(text):
        if valid_nie(m.group(1), m.group(2), m.group(3)):
            findings.append(("nie", m.start(), m.end(), "patron NIE (letra de control valida)"))
    ibans: list[tuple[int, int]] = []
    for m in _IBAN_RE.finditer(text):
        progress = _iban_from_candidate(m.group(1))
        if progress is not None:
            end = m.start(1) + progress
            ibans.append((m.start(1), end))
            findings.append(("iban", m.start(1), end, "patron IBAN (mod 97 valido)"))
    for m in _CARD_RE.finditer(text):
        digits = re.sub(r"[ \-]", "", m.group(1))
        if not valid_luhn(digits):
            continue
        if any(i <= m.start() and m.end() <= f for i, f in ibans):
            continue
        findings.append(("tarjeta", m.start(), m.end(), "patron de tarjeta (Luhn valido)"))

    findings.sort(key=lambda h: h[1])
    return findings


def detect_builtin(
    text: str,
    *,
    message_index: int = -1,
    conversation_actions: dict[str, str] | None = None,
    additional_spans: Sequence[tuple[int, int]] = (),
    precomputed_findings: list[tuple[str, int, int, str]] | None = None,
) -> list[Mark]:
    in_force_ones = _DEFAULT_ACTIONS | (conversation_actions or {})
    located = findings(text) if precomputed_findings is None else precomputed_findings
    spans = [(beginning, end) for _, beginning, end, _ in located]
    others = [*spans, *additional_spans]

    return [
        Mark(
            kind=kind,
            hidden_datum=cover(text[beginning:end]),
            excerpt=excerpt(text, beginning, end, others),
            reason=reason,
            action=in_force_ones[kind],
            message_index=message_index,
        )
        for kind, beginning, end, reason in located
    ]


def hints(text: str) -> list[str]:
    found_items: list[str] = []
    if _PHONE_RE.search(text):
        found_items.append("telefono")
    if "@" in text and _EMAIL_RE.search(text):
        found_items.append("correo")
    return found_items
