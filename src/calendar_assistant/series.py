"""Slicing a Series into Occurrences: pure deterministic logic, like dates — not the LLM.

The anchor is an aware UTC moment of the first Occurrence, but the weekday and
time of day matter in local time, so slicing happens in the local frame: in UTC
night occurrences jump across midnight, and after a clock change the time of day
gets clipped (lesson of _keep_time_of_day).
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, tzinfo

from tzlocal import get_localzone

from calendar_assistant.db.models import FREQ_DAILY, FREQ_WEEKDAYS, FREQ_WEEKLY
from calendar_assistant.db.repo import as_utc

HORIZON = timedelta(weeks=4)

_STEP_DAYS = {FREQ_DAILY: 1, FREQ_WEEKLY: 7, FREQ_WEEKDAYS: 1}

_FREQ_ALIASES = {
    "daily": FREQ_DAILY,
    "day": FREQ_DAILY,
    "ежедневно": FREQ_DAILY,
    "weekly": FREQ_WEEKLY,
    "week": FREQ_WEEKLY,
    "еженедельно": FREQ_WEEKLY,
    "weekdays": FREQ_WEEKDAYS,
    "weekday": FREQ_WEEKDAYS,
    "по будням": FREQ_WEEKDAYS,
}


def parse_recurrence(recurrence: object) -> tuple[str, int] | None:
    """The recurrence slot from the LLM parse: a (frequency, step) pair or None.

    Garbage, an unknown frequency or an empty object — there is no Series, the
    event is one-off: better to forget a repetition once than to store a false one.
    """
    if not isinstance(recurrence, dict):
        return None
    freq = recurrence.get("freq")
    if not isinstance(freq, str):
        return None
    canonical = _FREQ_ALIASES.get(freq.strip().lower())
    if canonical is None:
        return None
    interval = recurrence.get("interval")
    if isinstance(interval, bool) or not isinstance(interval, int):
        interval = 1
    return canonical, max(1, interval)


def first_occurrence(
    anchor: datetime,
    freq: str,
    interval: int,
    *,
    tz: tzinfo | None = None,
) -> datetime:
    """The first Occurrence of the Series: the anchor itself or the nearest matching day.

    A Sat/Sun anchor for weekdays moves to Monday — «по будням» doesn't do Saturdays.
    """
    found = expand_series(anchor, freq, interval, until=anchor + HORIZON, tz=tz)
    return found[0]


def expand_series(
    anchor: datetime,
    freq: str,
    interval: int,
    *,
    until: datetime,
    after: datetime | None = None,
    tz: tzinfo | None = None,
) -> list[datetime]:
    """Occurrences of the Series in the window (after, until] — aware UTC, ascending.

    after — already sliced (strict boundary; the anchor is included when after=None);
    until — the horizon inclusive. interval < 1 counts as 1; for weekdays
    interval is the step over weekdays (1 → all Mon-Fri). Unknown frequency is an error.
    """
    try:
        step_days = _STEP_DAYS[freq]
    except KeyError:
        raise ValueError(f"неизвестная частота Серии: {freq!r}") from None
    step = max(1, interval)
    local_tz = tz if tz is not None else get_localzone()
    base = as_utc(anchor).astimezone(local_tz).replace(tzinfo=None)
    horizon = as_utc(until)
    floor = as_utc(after) if after is not None else None
    found: list[datetime] = []
    weekday_index = 0
    n = 0
    while True:
        if freq == FREQ_WEEKDAYS:
            wall = base + timedelta(days=n)
        else:
            wall = base + timedelta(days=step_days * step * n)
        n += 1
        current = wall.replace(tzinfo=local_tz).astimezone(UTC)
        if current > horizon:
            return found
        if freq == FREQ_WEEKDAYS:
            if wall.weekday() >= 5:
                continue
            if weekday_index % step:
                weekday_index += 1
                continue
            weekday_index += 1
        if floor is not None and current <= floor:
            continue
        found.append(current)
