"""Нарезка Серии в Вхождения: чистая детерминированная логика, как даты — не LLM.

Якорь — aware UTC момент первого вхождения, но день недели и время суток
важны по местному часу, поэтому нарезка идёт в локальном кадре: в UTC ночные
вхождения перепрыгивают через полночь, а после перевода часов время суток
урезывает (урок _keep_time_of_day).
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, tzinfo

from tzlocal import get_localzone

from calendar_assistant.db.models import FREQ_DAILY, FREQ_WEEKDAYS, FREQ_WEEKLY
from calendar_assistant.db.repo import as_utc

# горизонт ленивой нарезки: юзер спросил → бот дотянул вхождения на 4 недели
HORIZON = timedelta(weeks=4)

_STEP_DAYS = {FREQ_DAILY: 1, FREQ_WEEKLY: 7, FREQ_WEEKDAYS: 1}

# слот recurrence приходит из LLM: каноничные значения + очевидные синонимы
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
    """Слот recurrence из разбора LLM: пара (частота, шаг) либо None.

    Мусор, неизвестная частота или пустой объект — Серии нет, событие разовое:
    лучше один раз забыть повторение, чем сохранить ложное.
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
    """Первое Вхождение Серии: сам якорь либо ближайший подходящий день.

    Сб/вс якоря у weekdays уходит на понедельник — «по будням» не субботит.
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
    """Вхождения Серии в окне (after, until] — aware UTC, по возрастанию.

    after — уже нарезанное (граница строгая, якорь входит, когда after=None);
    until — горизонт включительно. interval<1 считается за 1; у weekdays
    interval — шаг по будням (1 → все пн-пт). Неизвестная частота — ошибка.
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
