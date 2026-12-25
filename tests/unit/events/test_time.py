import subprocess
import sys
from datetime import UTC, datetime, timedelta

import pytest

from proyecto_y.domain.events import ReminderTrigger, Repetition
from proyecto_y.events.event_time import (
    UnknownZone,
    UnreadableTrigger,
    describe,
    next_item,
    system_zone,
    validate_local_when,
    zone,
)

MADRID = "Europe/Madrid"
LIMA = "America/Lima"
NEW_YORK = "America/New_York"


def _reminder(
    local_datetime: str,
    name_zone: str = LIMA,
    repetition: Repetition = Repetition.ONE_TIME,
    weekdays: tuple[int, ...] = (),
    month_day: int | None = None,
) -> ReminderTrigger:
    return ReminderTrigger(
        local_datetime=local_datetime,
        zone=name_zone,
        repetition=repetition,
        weekdays=weekdays,
        month_day=month_day,
    )


def test_system_zone_returns_iana_name_of_tzlocal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("tzlocal.get_localzone_name", lambda: "Europe/Madrid")
    assert system_zone() == "Europe/Madrid"


def test_synthetic_system_zone_if_tzlocal_returns_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("tzlocal.get_localzone_name", lambda: None)
    monkeypatch.setattr("proyecto_y.events.event_time._system_offset", lambda: timedelta(hours=-5))
    assert system_zone() == "UTC-05:00"


def test_synthetic_system_zone_if_tzlocal_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fails() -> str:
        raise RuntimeError("tzlocal no sabe que zona es esta")

    monkeypatch.setattr("tzlocal.get_localzone_name", _fails)
    monkeypatch.setattr("proyecto_y.events.event_time._system_offset", lambda: timedelta(hours=5, minutes=30))
    assert system_zone() == "UTC+05:30"


def test_synthetic_system_zone_if_tzlocal_cannot_be_imported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "tzlocal", None)
    monkeypatch.setattr("proyecto_y.events.event_time._system_offset", lambda: timedelta(hours=-5))
    assert system_zone() == "UTC-05:00"


def test_importing_time_does_not_load_tzlocal_or_calendar_at_module_level() -> None:
    code = (
        "import sys\n"
        "import proyecto_y.events.event_time\n"
        "assert 'tzlocal' not in sys.modules, 'tzlocal se cargo al importar'\n"
        "assert 'calendar' not in sys.modules, 'calendar se cargo al importar'\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=30,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    assert result.returncode == 0, result.stderr


def test_zone_resolves_iana_name() -> None:
    tz = zone(MADRID)
    assert str(tz) == MADRID


def test_zone_resolves_negative_synthetic_to_a_fixed_offset() -> None:
    tz = zone("UTC-05:00")
    moment = datetime(2026, 1, 1, tzinfo=tz)
    assert moment.utcoffset() == timedelta(hours=-5)


def test_zone_resolves_positive_synthetic_with_minutes() -> None:
    tz = zone("UTC+05:30")
    moment = datetime(2026, 1, 1, tzinfo=tz)
    assert moment.utcoffset() == timedelta(hours=5, minutes=30)


def test_synthetic_zone_has_no_summer_schedule() -> None:
    tz = zone("UTC-05:00")
    summer = datetime(2026, 7, 1, tzinfo=tz)
    winter = datetime(2026, 1, 1, tzinfo=tz)
    assert summer.utcoffset() == winter.utcoffset() == timedelta(hours=-5)


def test_unknown_zone_for_a_name_that_zoneinfo_does_not_resolve() -> None:
    with pytest.raises(UnknownZone):
        zone("Marte/Olympus")


@pytest.mark.parametrize(
    "name",
    ["  ", "/etc/localtime", "../../secretos", "UTC+99:00", ""],
    ids=["espacios", "absolute_path", "traversal", "sintetico_horas_fuera_de_rango", "vacio"],
)
def test_unknown_zone_for_dangerous_or_invalid_names(name: str) -> None:
    with pytest.raises(UnknownZone):
        zone(name)


def test_unknown_zone_is_an_illformed_trigger() -> None:
    assert issubclass(UnknownZone, UnreadableTrigger)


@pytest.mark.parametrize("name", ["UTC+00:99", "UTC+00:60", "UTC+24:00"])
def test_synthetic_zone_out_of_range_is_unknown_zone(name: str) -> None:
    with pytest.raises(UnknownZone):
        zone(name)


def test_synthetic_zone_minus_zero_treated_as_plus_zero() -> None:
    tz = zone("UTC-00:00")
    moment = datetime(2026, 1, 1, tzinfo=tz)
    assert moment.utcoffset() == timedelta(0)


def test_synthetic_zone_rejects_a_final_line_break() -> None:
    with pytest.raises(UnknownZone):
        zone("UTC-05:00\n")


def test_synthetic_zone_rejects_a_digit_of_full_width() -> None:
    with pytest.raises(UnknownZone):
        zone(f"UTC-05:0{chr(0xFF15)}")


@pytest.mark.parametrize("text", ["2026-09-05T09:00", "2026-09-05 09:00", "2026-09-05T09:00:30"])
def test_validate_when_local_accepts_iso_locale_formats(text: str) -> None:
    now = datetime(2026, 9, 1, 0, 0, tzinfo=UTC)
    result = validate_local_when(text, LIMA, now)
    assert result.tzinfo is not None
    assert (result.hour, result.minute) == (9, 0)


@pytest.mark.parametrize(
    "text",
    [
        "05/09/2026 09:00",
        "manana a las 9",
        "",
        "2026-09-05",
        "2026-09-05T09",
        "2026-13-05T09:00",
    ],
)
def test_validate_when_local_rejects_non_iso_format(text: str) -> None:
    now = datetime(2026, 9, 1, 0, 0, tzinfo=UTC)
    with pytest.raises(ValueError):
        validate_local_when(text, LIMA, now)


@pytest.mark.parametrize("text", ["2026-09-05T09:00:00+02:00", "2026-09-05T09:00:00Z", "2026-09-05T09:00:00-05:00"])
def test_validate_when_local_rejects_text_with_offset_or_z(text: str) -> None:
    now = datetime(2026, 9, 1, 0, 0, tzinfo=UTC)
    with pytest.raises(ValueError):
        validate_local_when(text, LIMA, now)


def test_validate_when_local_rejects_fractional_seconds() -> None:
    now = datetime(2026, 9, 1, 0, 0, tzinfo=UTC)
    with pytest.raises(ValueError):
        validate_local_when("2026-09-05T09:00:00.123", LIMA, now)


def test_validate_when_local_rejects_past() -> None:
    now = datetime(2026, 9, 5, 14, 0, tzinfo=UTC)
    with pytest.raises(ValueError, match="pasado"):
        validate_local_when("2026-09-05T08:00", LIMA, now)


def test_validate_when_local_rejects_exactly_now() -> None:
    now = datetime(2026, 9, 5, 14, 0, tzinfo=UTC)
    with pytest.raises(ValueError, match="pasado"):
        validate_local_when("2026-09-05T09:00", LIMA, now)


def test_validate_when_local_accepts_one_second_after_now() -> None:
    now = datetime(2026, 9, 5, 14, 0, 0, tzinfo=UTC)
    result = validate_local_when("2026-09-05T09:00:01", LIMA, now)
    assert result.second == 1


def test_validate_when_local_accepts_exactly_366_days_view() -> None:
    now = datetime(2026, 9, 5, 14, 0, tzinfo=UTC)
    boundary_limit = now + timedelta(days=366)
    limit_local = boundary_limit.astimezone(zone(LIMA))
    text = limit_local.strftime("%Y-%m-%dT%H:%M")
    result = validate_local_when(text, LIMA, now)
    assert result.astimezone(UTC) == boundary_limit.replace(microsecond=0)


def test_validate_when_local_rejects_367_days_lookback() -> None:
    now = datetime(2026, 9, 5, 14, 0, tzinfo=UTC)
    beyond = now + timedelta(days=367)
    beyond_local = beyond.astimezone(zone(LIMA))
    text = beyond_local.strftime("%Y-%m-%dT%H:%M")
    with pytest.raises(ValueError, match="366"):
        validate_local_when(text, LIMA, now)


def test_validate_unknown_local_zone() -> None:
    now = datetime(2026, 9, 1, 0, 0, tzinfo=UTC)
    with pytest.raises(UnknownZone):
        validate_local_when("2026-09-05T09:00", "Marte/Olympus", now)


def test_validate_when_local_rejects_naive_now() -> None:
    now_naive = datetime(2026, 9, 1, 0, 0)
    with pytest.raises(ValueError, match="aware"):
        validate_local_when("2026-09-05T09:00", LIMA, now_naive)


def test_validate_when_local_rejects_far_future_year() -> None:
    now = datetime(2026, 9, 1, 0, 0, tzinfo=UTC)
    with pytest.raises(ValueError):
        validate_local_when("9999-12-31T23:59", LIMA, now)


def test_validate_when_local_rejects_final_line_break() -> None:
    now = datetime(2026, 9, 1, 0, 0, tzinfo=UTC)
    with pytest.raises(ValueError):
        validate_local_when("2026-09-05T09:00\n", LIMA, now)


def test_validate_when_local_rejects_full_width_unicode_digits() -> None:
    now = datetime(2026, 9, 1, 0, 0, tzinfo=UTC)
    full_year_width = "".join(chr(0xFF10 + int(digit)) for digit in "2026")
    with pytest.raises(ValueError):
        validate_local_when(f"{full_year_width}-09-05T09:00", LIMA, now)


def test_validate_when_local_nonexistent_hour_dst_advances() -> None:
    now = datetime(2026, 3, 28, 0, 0, tzinfo=UTC)
    result = validate_local_when("2026-03-29T02:30", MADRID, now)
    assert (result.hour, result.minute) == (3, 30)
    assert result.utcoffset() == timedelta(hours=2)


def test_validate_when_local_ambiguous_hour_dst_takes_first() -> None:
    now = datetime(2026, 10, 24, 0, 0, tzinfo=UTC)
    result = validate_local_when("2026-10-25T02:30", MADRID, now)
    assert (result.hour, result.minute) == (2, 30)
    assert result.utcoffset() == timedelta(hours=2)


def test_next_once_in_the_future_returns_the_moment() -> None:
    d = _reminder("2026-09-05T09:00", LIMA, Repetition.ONE_TIME)
    now = datetime(2026, 9, 1, 0, 0, tzinfo=UTC)
    result = next_item(d, now)
    assert result == datetime(2026, 9, 5, 14, 0, tzinfo=UTC)


def test_next_once_in_the_past_without_prior_fire_returns_the_moment() -> None:
    d = _reminder("2026-09-05T09:00", LIMA, Repetition.ONE_TIME)
    now = datetime(2026, 9, 10, 0, 0, tzinfo=UTC)
    result = next_item(d, now, last_firing=None)
    assert result == datetime(2026, 9, 5, 14, 0, tzinfo=UTC)


def test_next_once_in_the_past_with_prior_fire_returns_none() -> None:
    d = _reminder("2026-09-05T09:00", LIMA, Repetition.ONE_TIME)
    now = datetime(2026, 9, 10, 0, 0, tzinfo=UTC)
    result = next_item(d, now, last_firing=datetime(2026, 9, 5, 14, 0, tzinfo=UTC))
    assert result is None


def test_next_once_in_the_future_with_prior_fire_equal_returns_the_moment() -> None:
    d = _reminder("2026-09-05T09:00", LIMA, Repetition.ONE_TIME)
    now = datetime(2026, 9, 1, 0, 0, tzinfo=UTC)
    result = next_item(d, now, last_firing=datetime(2026, 1, 1, 0, 0, tzinfo=UTC))
    assert result == datetime(2026, 9, 5, 14, 0, tzinfo=UTC)


def test_next_once_with_prior_fire_and_now_exactly_returns_none() -> None:
    d = _reminder("2026-09-05T09:00", LIMA, Repetition.ONE_TIME)
    instant = datetime(2026, 9, 5, 14, 0, tzinfo=UTC)
    result = next_item(d, instant, last_firing=instant)
    assert result is None


def test_next_rejects_now_naive() -> None:
    d = _reminder("2026-09-05T09:00", LIMA, Repetition.ONE_TIME)
    now_naive = datetime(2026, 9, 1, 0, 0)
    with pytest.raises(ValueError, match="aware"):
        next_item(d, now_naive)


def test_next_daily_today_if_local_time_hasnt_passed_yet() -> None:
    d = _reminder("2026-01-01T09:00", LIMA, Repetition.DAILY)
    now = datetime(2026, 9, 5, 13, 0, tzinfo=UTC)
    result = next_item(d, now)
    assert result == datetime(2026, 9, 5, 14, 0, tzinfo=UTC)


def test_next_daily_tomorrow_if_local_time_has_passed() -> None:
    d = _reminder("2026-01-01T09:00", LIMA, Repetition.DAILY)
    now = datetime(2026, 9, 5, 15, 0, tzinfo=UTC)
    result = next_item(d, now)
    assert result == datetime(2026, 9, 6, 14, 0, tzinfo=UTC)


def test_next_daily_in_lima_without_dst_always_24_hours_exact() -> None:
    d = _reminder("2026-01-01T09:00", LIMA, Repetition.DAILY)
    now = datetime(2026, 9, 5, 13, 0, tzinfo=UTC)
    first = next_item(d, now)
    assert first is not None
    second = next_item(d, first)
    assert second is not None
    assert second - first == timedelta(hours=24)


def test_next_daily_crosses_the_advance_night_madrid_23_hours() -> None:
    d = _reminder("2026-01-01T09:00", MADRID, Repetition.DAILY)
    now = datetime(2026, 3, 28, 6, 0, tzinfo=UTC)
    day_28 = next_item(d, now)
    assert day_28 is not None
    assert day_28.astimezone(zone(MADRID)).strftime("%Y-%m-%d %H:%M") == "2026-03-28 09:00"
    day_29 = next_item(d, day_28)
    assert day_29 is not None
    assert day_29.astimezone(zone(MADRID)).strftime("%Y-%m-%d %H:%M") == "2026-03-29 09:00"
    assert day_29 - day_28 == timedelta(hours=23)


def test_next_daily_crosses_the_delay_night_madrid_25_hours() -> None:
    d = _reminder("2026-01-01T09:00", MADRID, Repetition.DAILY)
    now = datetime(2026, 10, 24, 6, 0, tzinfo=UTC)
    day_24 = next_item(d, now)
    assert day_24 is not None
    day_25 = next_item(d, day_24)
    assert day_25 is not None
    assert day_25.astimezone(zone(MADRID)).strftime("%Y-%m-%d %H:%M") == "2026-10-25 09:00"
    assert day_25 - day_24 == timedelta(hours=25)


def test_next_daily_with_local_zone_inside_dst_gap_advances() -> None:
    d = _reminder("2026-01-01T02:30", MADRID, Repetition.DAILY)
    now = datetime(2026, 3, 29, 0, 0, tzinfo=UTC)
    result = next_item(d, now)
    assert result is not None
    local = result.astimezone(zone(MADRID))
    assert (local.year, local.month, local.day) == (2026, 3, 29)
    assert (local.hour, local.minute) == (3, 30)


def test_next_daily_with_synthetic_zone_without_dst() -> None:
    d = _reminder("2026-01-01T09:00", "UTC-05:00", Repetition.DAILY)
    now = datetime(2026, 9, 5, 13, 0, tzinfo=UTC)
    first = next_item(d, now)
    assert first is not None
    second = next_item(d, first)
    assert second is not None
    assert second - first == timedelta(hours=24)


def test_next_daily_today_in_local_not_in_utc() -> None:
    d = _reminder("2026-01-01T22:00", LIMA, Repetition.DAILY)
    now = datetime(2026, 9, 5, 2, 0, tzinfo=UTC)
    result = next_item(d, now)
    assert result == datetime(2026, 9, 5, 3, 0, tzinfo=UTC)


def test_next_daily_doesnt_fire_before_start_date() -> None:
    d = _reminder("2026-12-14T09:00", LIMA, Repetition.DAILY)
    now = datetime(2026, 9, 5, 0, 0, tzinfo=UTC)
    result = next_item(d, now)
    assert result == datetime(2026, 12, 14, 14, 0, tzinfo=UTC)


def test_next_with_start_date_in_past_behaves_as_today() -> None:
    d = _reminder("2020-01-01T09:00", LIMA, Repetition.DAILY)
    now = datetime(2026, 9, 5, 13, 0, tzinfo=UTC)
    result = next_item(d, now)
    assert result == datetime(2026, 9, 5, 14, 0, tzinfo=UTC)


def test_next_overflowed_date_is_illegible_trigger() -> None:
    d = _reminder("2026-01-01T09:00", MADRID, Repetition.DAILY)
    now = datetime(9999, 12, 31, 23, 59, 59, tzinfo=UTC)
    with pytest.raises(UnreadableTrigger):
        next_item(d, now)


def test_next_weekly_today_if_today_is_listed_and_not_passed() -> None:
    d = _reminder("2026-01-01T09:00", LIMA, Repetition.WEEKLY, weekdays=(1, 4))
    now = datetime(2026, 9, 7, 13, 0, tzinfo=UTC)
    result = next_item(d, now)
    assert result == datetime(2026, 9, 7, 14, 0, tzinfo=UTC)


def test_next_weekly_moves_to_next_day_listed_if_today_already_passed() -> None:
    d = _reminder("2026-01-01T09:00", LIMA, Repetition.WEEKLY, weekdays=(1, 4))
    now = datetime(2026, 9, 7, 15, 0, tzinfo=UTC)
    result = next_item(d, now)
    assert result == datetime(2026, 9, 10, 14, 0, tzinfo=UTC)


def test_next_weekly_runs_next_week() -> None:
    d = _reminder("2026-01-01T09:00", LIMA, Repetition.WEEKLY, weekdays=(1, 4))
    now = datetime(2026, 9, 11, 13, 0, tzinfo=UTC)
    result = next_item(d, now)
    assert result == datetime(2026, 9, 14, 14, 0, tzinfo=UTC)


def test_next_weekly_without_weekday_is_an_error() -> None:
    d = _reminder("2026-01-01T09:00", LIMA, Repetition.WEEKLY, weekdays=())
    now = datetime(2026, 9, 5, 0, 0, tzinfo=UTC)
    with pytest.raises(ValueError):
        next_item(d, now)


def test_next_weekly_without_weekday_is_undecipherable_trigger() -> None:
    d = _reminder("2026-01-01T09:00", LIMA, Repetition.WEEKLY, weekdays=())
    now = datetime(2026, 9, 5, 0, 0, tzinfo=UTC)
    with pytest.raises(UnreadableTrigger):
        next_item(d, now)


def test_next_weekly_today_locally_not_utc() -> None:
    d = _reminder("2026-01-01T22:00", LIMA, Repetition.WEEKLY, weekdays=(5,))
    now = datetime(2026, 9, 5, 2, 0, tzinfo=UTC)
    result = next_item(d, now)
    assert result == datetime(2026, 9, 5, 3, 0, tzinfo=UTC)


def test_next_weekly_sunday_only_runs_once_without_blowing_up() -> None:
    d = _reminder("2026-01-01T09:00", LIMA, Repetition.WEEKLY, weekdays=(7,))
    now = datetime(2026, 9, 6, 15, 0, tzinfo=UTC)
    result = next_item(d, now)
    assert result == datetime(2026, 9, 13, 14, 0, tzinfo=UTC)


def test_next_weekly_now_exactly_on_one_occurrence_skips_to_next() -> None:
    d = _reminder("2026-01-01T09:00", LIMA, Repetition.WEEKLY, weekdays=(1,))
    now = datetime(2026, 9, 7, 14, 0, tzinfo=UTC)
    result = next_item(d, now)
    assert result == datetime(2026, 9, 14, 14, 0, tzinfo=UTC)


def test_next_weekly_does_not_fire_before_start_date() -> None:
    d = _reminder("2026-12-14T09:00", LIMA, Repetition.WEEKLY, weekdays=(1,))
    now = datetime(2026, 9, 5, 0, 0, tzinfo=UTC)
    result = next_item(d, now)
    assert result == datetime(2026, 12, 14, 14, 0, tzinfo=UTC)


def test_next_month_normal_day_of_current_month() -> None:
    d = _reminder("2026-01-01T09:00", LIMA, Repetition.MONTHLY, month_day=15)
    now = datetime(2026, 9, 1, 0, 0, tzinfo=UTC)
    result = next_item(d, now)
    assert result == datetime(2026, 9, 15, 14, 0, tzinfo=UTC)


def test_next_monthly_day_31_in_30_day_month_falls_on_last_day() -> None:
    d = _reminder("2026-01-01T09:00", LIMA, Repetition.MONTHLY, month_day=31)
    now = datetime(2026, 9, 1, 0, 0, tzinfo=UTC)
    result = next_item(d, now)
    assert result == datetime(2026, 9, 30, 14, 0, tzinfo=UTC)


def test_next_month_moves_to_next_month_if_already_passed() -> None:
    d = _reminder("2026-01-01T09:00", LIMA, Repetition.MONTHLY, month_day=1)
    now = datetime(2026, 9, 5, 0, 0, tzinfo=UTC)
    result = next_item(d, now)
    assert result == datetime(2026, 10, 1, 14, 0, tzinfo=UTC)


def test_next_monthly_crosses_year() -> None:
    d = _reminder("2026-01-01T09:00", LIMA, Repetition.MONTHLY, month_day=1)
    now = datetime(2026, 12, 5, 0, 0, tzinfo=UTC)
    result = next_item(d, now)
    assert result == datetime(2027, 1, 1, 14, 0, tzinfo=UTC)


def test_next_month_without_day_month_is_an_error() -> None:
    d = _reminder("2026-01-01T09:00", LIMA, Repetition.MONTHLY, month_day=None)
    now = datetime(2026, 9, 5, 0, 0, tzinfo=UTC)
    with pytest.raises(ValueError):
        next_item(d, now)


def test_next_month_without_day_month_is_illformed_trigger() -> None:
    d = _reminder("2026-01-01T09:00", LIMA, Repetition.MONTHLY, month_day=None)
    now = datetime(2026, 9, 5, 0, 0, tzinfo=UTC)
    with pytest.raises(UnreadableTrigger):
        next_item(d, now)


def test_next_month_today_local_not_utc() -> None:
    d = _reminder("2026-01-01T23:00", LIMA, Repetition.MONTHLY, month_day=30)
    now = datetime(2026, 10, 1, 2, 0, tzinfo=UTC)
    result = next_item(d, now)
    assert result == datetime(2026, 10, 1, 4, 0, tzinfo=UTC)


def test_next_month_does_not_fire_before_start_date() -> None:
    d = _reminder("2026-12-14T09:00", LIMA, Repetition.MONTHLY, month_day=14)
    now = datetime(2026, 9, 5, 0, 0, tzinfo=UTC)
    result = next_item(d, now)
    assert result == datetime(2026, 12, 14, 14, 0, tzinfo=UTC)


def test_next_unknown_zone_is_illegible_trigger() -> None:
    d = _reminder("2026-09-05T09:00", "Marte/Olympus", Repetition.ONE_TIME)
    now = datetime(2026, 9, 1, 0, 0, tzinfo=UTC)
    with pytest.raises(UnreadableTrigger):
        next_item(d, now)


def test_next_local_datetime_illegible_is_illegible_trigger() -> None:
    d = _reminder("no es una fecha", LIMA, Repetition.ONE_TIME)
    now = datetime(2026, 9, 1, 0, 0, tzinfo=UTC)
    with pytest.raises(UnreadableTrigger):
        next_item(d, now)


def test_describe_once_with_synthetic_zone() -> None:
    d = _reminder("2026-09-03T09:00", "UTC-05:00", Repetition.ONE_TIME)
    assert describe(d) == "jueves 3 de septiembre, 09:00 (UTC-5), una vez"


def test_describe_daily() -> None:
    d = _reminder("2026-09-03T09:00", MADRID, Repetition.DAILY)
    assert describe(d) == "cada día a las 09:00 (Europe/Madrid)"


def test_describe_weekly_two_days() -> None:
    d = _reminder("2026-09-03T09:00", MADRID, Repetition.WEEKLY, weekdays=(1, 4))
    assert describe(d) == "cada lunes y jueves a las 09:00 (Europe/Madrid)"


def test_describe_monthly() -> None:
    d = _reminder("2026-09-03T09:00", MADRID, Repetition.MONTHLY, month_day=1)
    assert describe(d) == "el día 1 de cada mes a las 09:00 (Europe/Madrid)"


def test_describe_synthetic_zone_with_minutes() -> None:
    d = _reminder("2026-09-03T09:00", "UTC+05:30", Repetition.DAILY)
    assert describe(d) == "cada día a las 09:00 (UTC+5:30)"


def test_describe_synthetic_zone_zero_never_exits_with_minus_sign() -> None:
    d = _reminder("2026-09-03T09:00", "UTC-00:00", Repetition.DAILY)
    assert describe(d) == "cada día a las 09:00 (UTC+0)"


def test_describe_weekly_deduplicates_and_orders_days() -> None:
    d = _reminder("2026-09-03T09:00", MADRID, Repetition.WEEKLY, weekdays=(4, 1, 1))
    assert describe(d) == "cada lunes y jueves a las 09:00 (Europe/Madrid)"


def test_describe_weekly_one_day_only() -> None:
    d = _reminder("2026-09-03T09:00", MADRID, Repetition.WEEKLY, weekdays=(1,))
    assert describe(d) == "cada lunes a las 09:00 (Europe/Madrid)"


def test_describe_unknown_zone_is_ilegible_trigger() -> None:
    d = _reminder("2026-09-05T09:00", "Marte/Olympus", Repetition.ONE_TIME)
    with pytest.raises(UnreadableTrigger):
        describe(d)


def test_describe_local_ilegible_date_time_is_ilegible_trigger() -> None:
    d = _reminder("no es una fecha", LIMA, Repetition.ONE_TIME)
    with pytest.raises(UnreadableTrigger):
        describe(d)


def test_describe_weekly_without_weekday_is_ilegible_trigger() -> None:
    d = _reminder("2026-09-03T09:00", LIMA, Repetition.WEEKLY, weekdays=())
    with pytest.raises(UnreadableTrigger):
        describe(d)


def test_describe_monthly_without_day_month_is_ilegible_trigger() -> None:
    d = _reminder("2026-09-03T09:00", LIMA, Repetition.MONTHLY, month_day=None)
    with pytest.raises(UnreadableTrigger):
        describe(d)
