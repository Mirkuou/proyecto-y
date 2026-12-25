import timeit
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from proyecto_y.appearance import ConversationRow, Group, group_items, group_title

MADRID = ZoneInfo("Europe/Madrid")
NOW = datetime(2026, 9, 25, 10, 0, tzinfo=MADRID)


def _group_of(activity: datetime, now: datetime = NOW) -> str:
    [group] = group_items([ConversationRow(1, "x", activity)], now)
    return group.title


@pytest.mark.parametrize(
    ("activity", "expected"),
    [
        (datetime(2026, 9, 25, 0, 0, 30, tzinfo=MADRID), "Hoy"),
        (datetime(2026, 9, 24, 23, 59, 30, tzinfo=MADRID), "Ayer"),
        (datetime(2026, 9, 23, 12, 0, tzinfo=MADRID), "Últimos 7 días"),
        (datetime(2026, 9, 18, 12, 0, tzinfo=MADRID), "Últimos 7 días"),
        (datetime(2026, 9, 17, 12, 0, tzinfo=MADRID), "Últimos 30 días"),
        (datetime(2026, 8, 26, 12, 0, tzinfo=MADRID), "Últimos 30 días"),
        (datetime(2026, 8, 25, 12, 0, tzinfo=MADRID), "Agosto"),
        (datetime(2026, 1, 2, 12, 0, tzinfo=MADRID), "Enero"),
        (datetime(2025, 12, 31, 12, 0, tzinfo=MADRID), "2025"),
        (datetime(2026, 9, 26, 12, 0, tzinfo=MADRID), "Hoy"),
    ],
)
def test_each_limit(activity: datetime, expected: str) -> None:
    assert _group_of(activity) == expected


def test_groups_by_local_hour_and_not_utc() -> None:
    assert _group_of(datetime(2026, 9, 24, 22, 30, tzinfo=UTC)) == "Hoy"


def test_today_is_the_local_day_now_and_not_utc() -> None:
    now = datetime(2026, 9, 25, 0, 30, tzinfo=MADRID)
    assert now.astimezone(UTC).date() == datetime(2026, 9, 24).date()
    assert _group_of(datetime(2026, 9, 24, 23, 0, tzinfo=MADRID), now) == "Ayer"
    assert _group_of(datetime(2026, 9, 25, 0, 10, tzinfo=MADRID), now) == "Hoy"


def test_midnight_is_not_a_subtraction_of_24_hours() -> None:
    activity = datetime(2026, 9, 24, 23, 59, 30, tzinfo=MADRID)
    assert (NOW - activity).days == 0
    assert _group_of(activity) == "Ayer"


def test_month_change() -> None:
    now = datetime(2026, 10, 1, 10, 0, tzinfo=MADRID)
    assert _group_of(datetime(2026, 9, 30, 18, 0, tzinfo=MADRID), now) == "Ayer"


def test_year_change_from_year_not_month() -> None:
    now = datetime(2027, 1, 3, 10, 0, tzinfo=MADRID)
    assert _group_of(datetime(2026, 12, 1, 12, 0, tzinfo=MADRID), now) == "2026"


def test_each_month_of_the_current_year_has_its_name() -> None:
    now = datetime(2026, 12, 31, 12, 0, tzinfo=MADRID)
    months = [_group_of(datetime(2026, month, 1, 12, 0, tzinfo=MADRID), now) for month in range(1, 12)]
    assert months == [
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
    ]


def test_dst_of_autumn() -> None:
    now = datetime(2026, 10, 25, 12, 0, tzinfo=MADRID)
    assert _group_of(datetime(2026, 10, 24, 23, 30, tzinfo=MADRID), now) == "Ayer"
    assert _group_of(datetime(2026, 10, 25, 0, 30, tzinfo=MADRID), now) == "Hoy"


def test_dst_of_spring() -> None:
    now = datetime(2026, 3, 29, 12, 0, tzinfo=MADRID)
    activity = datetime(2026, 3, 27, 23, 30, tzinfo=MADRID)
    assert activity.astimezone(UTC) == datetime(2026, 3, 27, 22, 30, tzinfo=UTC)
    assert _group_of(activity, now) == "Últimos 7 días"


def _row(ident: int, activity: datetime) -> ConversationRow:
    return ConversationRow(ident, f"conversacion {ident}", activity)


def test_groups_and_their_rows_go_from_most_recent_to_oldest() -> None:
    august = _row(1, datetime(2026, 8, 10, 12, 0, tzinfo=MADRID))
    early = _row(2, datetime(2026, 9, 25, 8, 0, tzinfo=MADRID))
    old = _row(3, datetime(2025, 6, 1, 12, 0, tzinfo=MADRID))
    yesterday = _row(4, datetime(2026, 9, 24, 12, 0, tzinfo=MADRID))
    late = _row(5, datetime(2026, 9, 25, 9, 30, tzinfo=MADRID))
    week = _row(6, datetime(2026, 9, 20, 12, 0, tzinfo=MADRID))

    groups = group_items([august, early, old, yesterday, late, week], NOW)

    assert groups == [
        Group("Hoy", (late, early)),
        Group("Ayer", (yesterday,)),
        Group("Últimos 7 días", (week,)),
        Group("Agosto", (august,)),
        Group("2025", (old,)),
    ]


def test_with_same_activity_first_goes_highest_id() -> None:
    moment = datetime(2026, 9, 25, 9, 0, tzinfo=MADRID)
    rows = [_row(7, moment), _row(9, moment), _row(8, moment)]

    [group] = group_items(rows, NOW)

    assert [row.id for row in group.rows] == [9, 8, 7]


def test_now_without_zone_is_error() -> None:
    with pytest.raises(ValueError, match="zona"):
        group_items([_row(1, NOW)], datetime(2026, 9, 25))


def test_an_activity_without_zone_is_treated_as_utc() -> None:
    no_zone = _row(1, datetime(2026, 9, 24, 22, 30))
    with_zone = _row(2, datetime(2026, 9, 24, 12, 0, tzinfo=MADRID))

    groups = group_items([with_zone, no_zone], NOW)

    assert groups == [Group("Hoy", (no_zone,)), Group("Ayer", (with_zone,))]


def test_no_rows_no_groups_exist() -> None:
    assert group_items([], NOW) == []


def test_many_rows_in_a_group_group_linearly_over_time() -> None:
    rows = [_row(i, NOW - timedelta(milliseconds=i)) for i in range(60_000)]

    [group] = group_items(rows, NOW)
    took = min(timeit.repeat(lambda: group_items(rows, NOW), number=1, repeat=3))

    assert group.title == "Hoy"
    assert len(group.rows) == 60_000
    assert group.rows[0].id == 0
    assert took < 0.4, f"{took:.2f} s para 60 000 filas"


def test_group_title_over_dates() -> None:
    today = NOW.date()
    assert group_title(today, today) == "Hoy"
    assert group_title(datetime(2026, 9, 24).date(), today) == "Ayer"
    assert group_title(datetime(2024, 2, 29).date(), today) == "2024"
