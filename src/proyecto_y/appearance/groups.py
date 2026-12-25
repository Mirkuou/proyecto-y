"""Agrupa las conversaciones por fecha: hoy, ayer, este mes…"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime

TODAY = "Hoy"
YESTERDAY = "Ayer"
LAST_7 = "Últimos 7 días"
LAST_30 = "Últimos 30 días"
MONTHS = (
    "Enero",
    "Febrero",
    "Marzo",
    "Abril",
    "Mayo",
    "Junio",
    "Julio",
    "Agosto",
    "Septiembre",
    "Octubre",
    "Noviembre",
    "Diciembre",
)


@dataclass(frozen=True, slots=True)
class ConversationRow:
    id: int
    title: str
    activity: datetime


@dataclass(frozen=True, slots=True)
class Group:
    title: str
    rows: tuple[ConversationRow, ...]


def group_title(day: date, today: date) -> str:
    days = (today - day).days
    if days <= 0:
        return TODAY
    if days == 1:
        return YESTERDAY
    if days <= 7:
        return LAST_7
    if days <= 30:
        return LAST_30
    if day.year == today.year:
        return MONTHS[day.month - 1]
    return str(day.year)


def _with_zone(moment: datetime) -> datetime:
    return moment.replace(tzinfo=UTC) if moment.tzinfo is None else moment


def group_items(rows: Sequence[ConversationRow], now: datetime) -> list[Group]:
    if now.tzinfo is None:
        raise ValueError("`ahora` tiene que llevar zona: los grupos son dias de la hora local")
    zone = now.tzinfo
    today = now.date()
    sorted_items = sorted(rows, key=lambda row: (_with_zone(row.activity), row.id), reverse=True)
    titles: list[str] = []
    joined: list[list[ConversationRow]] = []
    for row in sorted_items:
        title = group_title(_with_zone(row.activity).astimezone(zone).date(), today)
        if titles and titles[-1] == title:
            joined[-1].append(row)
        else:
            titles.append(title)
            joined.append([row])
    return [Group(title, tuple(its_rows)) for title, its_rows in zip(titles, joined, strict=True)]
