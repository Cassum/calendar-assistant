from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from dateparser.search import search_dates
from tzlocal import get_localzone

# «за N единиц» / «полчаса» — это сдвиги напоминаний, а не дата события
_OFFSET_TEXT_RE = re.compile(
    r"^(?:за\s+)?(?:"
    r"\d+\s*(?:минут\w*|мин\b|час\w*|секунд\w*|сек\b|дн\w*|недел\w*|мес\w*)"
    r"|полчаса|сутки"
    r")$",
    re.IGNORECASE,
)
# «в 15:00» / «15:00» без даты: dateparser с PREFER_DATES_FROM=future на
# прошедшем времени отдаёт мусор (1 сентября) — дату собираем сами
_TIME_ONLY_RE = re.compile(r"^(?:в\s+)?(\d{1,2}:\d{2})$", re.IGNORECASE)

# «01.10.2026» — формат, которым бот сам печатает события (strftime %d.%m.%Y):
# dateparser в strategy=split видит только год и подставляет дату RELATIVE_BASE
_ABS_DATE_RE = re.compile(r"(?<!\d)(\d{1,2})\.(\d{1,2})\.(\d{4})(?!\d)")
# время в любом месте реплики — к абсолютной дате
_CLOCK_ANY_RE = re.compile(r"\b(\d{1,2}):(\d{2})\b")

# «в 14 часов» — время, а не длительность: dateparser иначе даёт «база +14ч».
# «раз в N …» — частота серии, а не час: без (?<!раз\s) фраза «раз в 2 часа»
# переписывается в «раз в 02:00» и ломает разбор
_CLOCK_RE = re.compile(r"(?<!раз\s)\bв\s+(\d{1,2})\s*час(?:ов|а)?\b", re.IGNORECASE)
# «в 10 утра» / «в 9 вечера» — час в HH:00, вечер/ночь со сдвигом на 12
_MERIDIAN_RE = re.compile(r"(?<!раз\s)\bв\s+(\d{1,2})\s*(утра|дня|вечера|ночи)\b", re.IGNORECASE)

# «каждый день» / «ежедневно» — ритм, а не дата: dateparser такую фразу не понимает
# вовсе (и время рядом теряет), поэтому якорь собираем сами
_DAILY_RE = re.compile(
    r"\bежедневно\b|\bкаждый\s+(?:рабочий\s+|будний\s+)?день\b",
    re.IGNORECASE,
)

# дни недели во множественном падеже («по понедельникам») — dateparser понимает
# только единственное число («каждый понедельник»), а якорь Серии берётся из даты:
# без разбора множественного числа Серия «по понедельникам» нарезалась бы по дню
# разбора реплики, а не по понедельникам
_WEEKDAY_PLURAL_RE = re.compile(
    r"\bпо\s+("
    r"понедельникам|вторникам|средам|четвергам|пятницам|субботам|воскресеньям"
    r")\b"
    r"|\bкаждые\s+("
    r"понедельники|вторники|среды|четверги|пятницы|субботы|воскресенья"
    r")\b",
    re.IGNORECASE,
)
_WEEKDAY_INDEX = {
    "понедельникам": 0,
    "понедельники": 0,
    "вторникам": 1,
    "вторники": 1,
    "средам": 2,
    "среды": 2,
    "четвергам": 3,
    "четверги": 3,
    "пятницам": 4,
    "пятницы": 4,
    "субботам": 5,
    "субботы": 5,
    "воскресеньям": 6,
    "воскресенья": 6,
}


@dataclass(frozen=True)
class ParsedDateTime:
    """Разбор реплики на дату/время события.

    dt — момент события (aware UTC) либо None, если даты в реплике нет.
    has_date — назван ли конкретный день: «на 14:30» — только время, «на пятницу
    в 14:30» — день назван. Правка Серии без названного дня сохраняет её ритм.
    """

    dt: datetime | None
    has_date: bool


def _normalize_times(text: str) -> str:
    text = _CLOCK_RE.sub(lambda m: f"в {int(m.group(1)):02d}:00", text)

    def _meridian(m: re.Match) -> str:
        hour = int(m.group(1))
        if m.group(2).lower() in ("вечера", "ночи") and hour < 12:
            hour += 12
        return f"в {hour:02d}:00"

    return _MERIDIAN_RE.sub(_meridian, text)


def _local_naive_base(now: datetime | None) -> datetime:
    local_tz = get_localzone()
    if now is None:
        return datetime.now(tz=local_tz).replace(tzinfo=None)
    if now.tzinfo is not None:
        return now.astimezone(local_tz).replace(tzinfo=None)
    return now


def _to_utc(naive: datetime) -> datetime:
    return naive.replace(tzinfo=get_localzone()).astimezone(UTC)


def _absolute_datetime(text: str) -> datetime | None:
    """«01.10.2026 [в] 14:00» — дата в формате бота, без трактовки dateparser."""
    m = _ABS_DATE_RE.search(text)
    if m is None:
        return None
    day, month, year = (int(g) for g in m.groups())
    clock = _CLOCK_ANY_RE.search(text)
    hour, minute = (int(clock.group(1)), int(clock.group(2))) if clock else (0, 0)
    try:
        naive = datetime(year, month, day, hour, minute)
    except ValueError:  # 31.02.2026 — уходим в общий разбор
        return None
    return naive.replace(tzinfo=get_localzone()).astimezone(UTC)


def _clock_in(text: str) -> tuple[int, int] | None:
    """Часы и минуты из реплики — как «13:00»."""
    m = _CLOCK_ANY_RE.search(text)
    if m is None:
        return None
    return int(m.group(1)), int(m.group(2))


def _time_anchor(base: datetime, hour: int, minute: int) -> datetime:
    """Ближайший момент с этим временем суток: сегодня, если время не прошло, иначе завтра."""
    candidate = base.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if candidate <= base:
        candidate += timedelta(days=1)
    return candidate


def _weekday_anchor(base: datetime, weekday: int, hour: int, minute: int) -> datetime:
    """Ближайший момент в этом дне недели: сегодня, если время не прошло, иначе через неделю."""
    days_ahead = (weekday - base.weekday()) % 7
    candidate = base.replace(hour=hour, minute=minute, second=0, microsecond=0)
    candidate += timedelta(days=days_ahead)
    if candidate < base:
        candidate += timedelta(days=7)
    return candidate


def _plural_weekday_anchor(text: str, base: datetime) -> datetime | None:
    """«по понедельникам в 13:00» — ближайший понедельник в 13:00, а не «сегодня»."""
    m = _WEEKDAY_PLURAL_RE.search(text)
    if m is None:
        return None
    word = (m.group(1) or m.group(2)).lower()
    clock = _clock_in(text)
    hour, minute = clock if clock is not None else (0, 0)
    return _weekday_anchor(base, _WEEKDAY_INDEX[word], hour, minute)


def parse_event_datetime(text: str, now: datetime | None = None) -> ParsedDateTime:
    """Дата/время СОБЫТИЯ из реплики — детерминированный слой, не LLM.

    dateparser (ru) + RELATIVE_BASE=now: «завтра», «через 2 дня», «в пятницу».
    Абсолютная дата «01.10.2026» разбирается кодом — dateparser теряет день.
    Ритмы без даты («каждый день», «по понедельникам») разбираются кодом тоже:
    dateparser их не понимает, а якорь Серии берётся именно из даты.
    """
    normalized = _normalize_times(text)
    base = _local_naive_base(now)

    absolute = _absolute_datetime(normalized)
    if absolute is not None:
        return ParsedDateTime(absolute, True)

    plural = _plural_weekday_anchor(normalized, base)
    if plural is not None:
        return ParsedDateTime(_to_utc(plural), True)

    if _DAILY_RE.search(normalized):
        clock = _clock_in(normalized)
        if clock is None:
            return ParsedDateTime(None, False)
        return ParsedDateTime(_to_utc(_time_anchor(base, clock[0], clock[1])), False)

    matches = search_dates(
        normalized,
        languages=["ru"],
        settings={"RELATIVE_BASE": base, "PREFER_DATES_FROM": "future"},
    )
    chosen: tuple[str, datetime] | None = None
    for mtext, mdt in matches or []:
        if _OFFSET_TEXT_RE.match(mtext.strip()):
            continue
        chosen = (mtext.strip(), mdt)
        break
    if chosen is None:
        return ParsedDateTime(None, False)
    mtext, mdt = chosen

    time_only = _TIME_ONLY_RE.match(mtext)
    if time_only:
        hour, minute = (int(p) for p in time_only.group(1).split(":"))
        mdt = _time_anchor(base, hour, minute)

    if mdt.tzinfo is None:
        mdt = mdt.replace(tzinfo=get_localzone())
    return ParsedDateTime(mdt.astimezone(UTC), not time_only)


def extract_event_datetime(text: str, now: datetime | None = None) -> datetime | None:
    """Дата/время СОБЫТИЯ из реплики — детерминированный слой, не LLM.

    Возвращает aware UTC или None, если даты события нет (одни сдвиги не в счёт).
    Нужен ли факт «день назван» — бери parse_event_datetime.
    """
    return parse_event_datetime(text, now).dt
