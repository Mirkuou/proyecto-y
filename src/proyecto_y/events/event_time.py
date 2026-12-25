"""Fechas de los recordatorios, con zona y cambio de hora."""

import re
from datetime import UTC, date, datetime, time, timedelta, timezone, tzinfo
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from proyecto_y.domain.events import ReminderTrigger, Repetition


class UnreadableTrigger(ValueError):
    pass


class UnknownZone(UnreadableTrigger):
    pass


_SYNTHETIC_RE = re.compile(r"UTC([+-])([01]\d|2[0-3]):([0-5]\d)", re.ASCII)


def _system_offset() -> timedelta:
    offset = datetime.now().astimezone().utcoffset()
    return offset if offset is not None else timedelta(0)


def _synthetic_from_offset(offset: timedelta) -> str:
    total_minutes = int(offset.total_seconds() // 60)
    sign_mark = "+" if total_minutes >= 0 else "-"
    hours, minutes = divmod(abs(total_minutes), 60)
    return f"UTC{sign_mark}{hours:02d}:{minutes:02d}"


def system_zone() -> str:
    try:
        import tzlocal

        name = tzlocal.get_localzone_name()
    except Exception:
        name = None
    if name:
        return name
    return _synthetic_from_offset(_system_offset())


def zone(name: str) -> tzinfo:
    try:
        matches = _SYNTHETIC_RE.fullmatch(name)
        if matches is not None:
            sign_mark, hours, minutes = matches.groups()
            delta = timedelta(hours=int(hours), minutes=int(minutes))
            return timezone(-delta if sign_mark == "-" else delta)
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError, OSError, TypeError) as error:
        raise UnknownZone(f"la zona horaria «{name}» no existe") from error


def _locate(naive: datetime, tz: tzinfo) -> datetime:
    candidate = naive.replace(tzinfo=tz, fold=0)
    round_ = candidate.astimezone(UTC).astimezone(tz)
    if round_.replace(tzinfo=None) != naive:
        return round_
    return candidate


_FORMAT_RE = re.compile(
    r"(?P<year>[12]\d{3})-(?P<month>\d{2})-(?P<day>\d{2})"
    r"[T ](?P<hour>\d{2}):(?P<minuto>\d{2})(?::(?P<second>\d{2}))?",
    re.ASCII,
)


def _parse_local_iso_naive(text: str) -> datetime | None:
    matches = _FORMAT_RE.fullmatch(text)
    if matches is None:
        return None
    parts = matches.groupdict()
    try:
        return datetime(
            int(parts["year"]),
            int(parts["month"]),
            int(parts["day"]),
            int(parts["hour"]),
            int(parts["minuto"]),
            int(parts["second"] or 0),
        )
    except (ValueError, OverflowError):
        return None


def _parse_local_iso(text: str) -> datetime:
    result = _parse_local_iso_naive(text)
    if result is None:
        raise ValueError(
            "El formato de fecha y hora no es válido; usa ISO 8601 local, por "
            "ejemplo «2026-09-05T09:00» o «2026-09-05 09:00», sin zona horaria "
            "ni fracción de segundos."
        )
    return result


def _parse_local_iso_row(text: str) -> datetime:
    result = _parse_local_iso_naive(text)
    if result is None:
        raise UnreadableTrigger(f"la fecha y hora guardadas en la fila («{text}») no se pueden interpretar")
    return result


_DAYS_VIEW_LIMIT = 366


def validate_local_when(text: str, zone_name: str, now: datetime) -> datetime:
    if now.tzinfo is None:
        raise ValueError("«ahora» debe ser una fecha con zona horaria (aware), nunca naive.")
    naive = _parse_local_iso(text)
    tz = zone(zone_name)
    try:
        local = _locate(naive, tz)
    except OverflowError as error:
        raise ValueError("La fecha y hora no son válidas.") from error
    if local <= now:
        raise ValueError("La fecha y hora están en el pasado.")
    if local > now + timedelta(days=_DAYS_VIEW_LIMIT):
        raise ValueError(f"La fecha y hora están a más de {_DAYS_VIEW_LIMIT} días vista.")
    return local


def _utc_candidate(day: date, hour: time, tz: tzinfo) -> datetime:
    naive = datetime.combine(day, hour)
    return _locate(naive, tz).astimezone(UTC)


def _next_daily(hour: time, tz: tzinfo, now: datetime) -> datetime:
    today = now.astimezone(tz).date()
    today_candidate = _utc_candidate(today, hour, tz)
    if today_candidate > now:
        return today_candidate
    return _utc_candidate(today + timedelta(days=1), hour, tz)


def _next_weekly(hour: time, weekdays: tuple[int, ...], tz: tzinfo, now: datetime) -> datetime:
    today = now.astimezone(tz).date()
    days = set(weekdays)
    for offset in range(8):
        day = today + timedelta(days=offset)
        if day.isoweekday() not in days:
            continue
        candidate = _utc_candidate(day, hour, tz)
        if candidate > now:
            return candidate
    raise AssertionError("no se encontro ocurrencia semanal en los proximos 8 dias")


def _last_day_of_month(year: int, month: int) -> int:
    next_year, next_month = (year + 1, 1) if month == 12 else (year, month + 1)
    return (date(next_year, next_month, 1) - timedelta(days=1)).day


def _next_monthly(hour: time, month_day: int, tz: tzinfo, now: datetime) -> datetime:
    today = now.astimezone(tz).date()
    year, month = today.year, today.month
    for _ in range(13):
        day = min(month_day, _last_day_of_month(year, month))
        candidate = _utc_candidate(date(year, month, day), hour, tz)
        if candidate > now:
            return candidate
        month += 1
        if month > 12:
            month = 1
            year += 1
    raise AssertionError("no se encontro ocurrencia mensual en los proximos 12 meses")


def next_item(
    trigger: ReminderTrigger,
    now: datetime,
    *,
    last_firing: datetime | None = None,
) -> datetime | None:
    if now.tzinfo is None:
        raise ValueError("«ahora» debe ser una fecha con zona horaria (aware), nunca naive.")
    tz = zone(trigger.zone)
    naive_base = _parse_local_iso_row(trigger.local_datetime)

    try:
        base_utc = _locate(naive_base, tz).astimezone(UTC)
        match trigger.repetition:
            case Repetition.ONE_TIME:
                if last_firing is not None and base_utc <= now:
                    return None
                return base_utc
            case Repetition.DAILY:
                effective = max(now, base_utc - timedelta(microseconds=1))
                return _next_daily(naive_base.time(), tz, effective)
            case Repetition.WEEKLY:
                if not trigger.weekdays:
                    raise UnreadableTrigger("Un recordatorio semanal necesita al menos un dia de la semana.")
                effective = max(now, base_utc - timedelta(microseconds=1))
                return _next_weekly(naive_base.time(), trigger.weekdays, tz, effective)
            case Repetition.MONTHLY:
                if trigger.month_day is None:
                    raise UnreadableTrigger("Un recordatorio mensual necesita el dia del mes.")
                effective = max(now, base_utc - timedelta(microseconds=1))
                return _next_monthly(naive_base.time(), trigger.month_day, tz, effective)
            case _:
                raise UnreadableTrigger(f"repeticion desconocida: {trigger.repetition!r}")
    except UnreadableTrigger:
        raise
    except (ValueError, OverflowError) as error:
        raise UnreadableTrigger(f"no se pudo calcular la proxima ocurrencia de la fila guardada: {error}") from error


_WEEKDAYS = {
    1: "lunes",
    2: "martes",
    3: "miércoles",
    4: "jueves",
    5: "viernes",
    6: "sábado",
    7: "domingo",
}

_MONTHS = {
    1: "enero",
    2: "febrero",
    3: "marzo",
    4: "abril",
    5: "mayo",
    6: "junio",
    7: "julio",
    8: "agosto",
    9: "septiembre",
    10: "octubre",
    11: "noviembre",
    12: "diciembre",
}


def _zone_suffix(zone_name: str) -> str:
    matches = _SYNTHETIC_RE.fullmatch(zone_name)
    if matches is None:
        return zone_name
    sign_mark, hours, minutes = matches.groups()
    text_hours = str(int(hours))
    if text_hours == "0" and minutes == "00":
        return "UTC+0"
    if minutes == "00":
        return f"UTC{sign_mark}{text_hours}"
    return f"UTC{sign_mark}{text_hours}:{minutes}"


def _join_days(names: list[str]) -> str:
    if len(names) == 1:
        return names[0]
    return ", ".join(names[:-1]) + " y " + names[-1]


def describe(trigger: ReminderTrigger) -> str:
    zone(trigger.zone)
    naive = _parse_local_iso_row(trigger.local_datetime)
    text_time = naive.strftime("%H:%M")
    suffix = _zone_suffix(trigger.zone)

    match trigger.repetition:
        case Repetition.ONE_TIME:
            weekday = _WEEKDAYS[naive.isoweekday()]
            month = _MONTHS[naive.month]
            return f"{weekday} {naive.day} de {month}, {text_time} ({suffix}), una vez"
        case Repetition.DAILY:
            return f"cada día a las {text_time} ({suffix})"
        case Repetition.WEEKLY:
            if not trigger.weekdays:
                raise UnreadableTrigger("Un recordatorio semanal necesita al menos un dia de la semana.")
            names = [_WEEKDAYS[day] for day in sorted(set(trigger.weekdays))]
            return f"cada {_join_days(names)} a las {text_time} ({suffix})"
        case Repetition.MONTHLY:
            if trigger.month_day is None:
                raise UnreadableTrigger("Un recordatorio mensual necesita el dia del mes.")
            return f"el día {trigger.month_day} de cada mes a las {text_time} ({suffix})"
        case _:
            raise UnreadableTrigger(f"repeticion desconocida: {trigger.repetition!r}")
