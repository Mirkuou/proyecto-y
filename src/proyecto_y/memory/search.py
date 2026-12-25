"""Funciones puras de la búsqueda en memoria."""

import re
import unicodedata
from collections.abc import Mapping, Sequence
from datetime import datetime

BONUS_FTS = 0.002
RECENCY_WEIGHT = 0.001
HALF_LIFE_DAYS = 30.0
MAX_TERMS = 64
_WORD = re.compile(r"[^\W\d_]{3,}|\d{3,}")


def normalize(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    without_accents = "".join(c for c in decomposed if not unicodedata.combining(c))
    return " ".join(without_accents.lower().split())


def fts_query(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    words = _WORD.findall(text)
    terms = dict.fromkeys(p.lower() for p in words)
    return " OR ".join(f'"{t}"' for t in list(terms)[:MAX_TERMS])


def recency(moment: datetime, now: datetime, half_life_days: float = HALF_LIFE_DAYS) -> float:
    assert half_life_days > 0
    age_days = max(0.0, (now - moment).total_seconds() / 86400.0)
    return float(2.0 ** (-age_days / half_life_days))


def merge(
    by_vector: Sequence[tuple[int, float]],
    by_fts: Sequence[int],
    distances: Mapping[int, float],
    moments: Mapping[int, datetime],
    now: datetime,
    k: int,
) -> list[int]:
    if k <= 0:
        return []
    fts_position: dict[int, int] = {}
    for set_value, identifier in enumerate(by_fts):
        fts_position.setdefault(identifier, set_value)
    distance = {**distances, **dict(by_vector)}
    no_match = not distance
    order: list[tuple[float, int]] = []
    for i in {*(j for j, _ in by_vector), *fts_position}:
        in_fts = i in fts_position
        if no_match:
            similarity = 1.0 / (1.0 + fts_position[i])
        elif i in distance:
            similarity = max(0.0, 1.0 - distance[i])
        else:
            similarity = 0.0
        r = recency(moments[i], now) if i in moments else 0.0
        total = similarity + (BONUS_FTS if in_fts else 0.0) + RECENCY_WEIGHT * r
        order.append((total, -i))
    order.sort(reverse=True)
    return [-i for _, i in order[:k]]
