from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta

from dateparser.search import search_dates
from tzlocal import get_localzone

_OFFSET_TEXT_RE = re.compile(
    r"^(?:за\s+)?(?:"
    r"\d+\s*(?:минут\w*|мин\b|час\w*|секунд\w*|сек\b|дн\w*|недел\w*|мес\w*)"
    r"|полчаса|сутки"
    r")$",
    re.IGNORECASE,
)
_CLOCK_ANY_RE = re.compile(r"\b(\d{1,2}):(\d{2})\b")

_CLOCK_RE = re.compile(r"(?<!раз\s)\bв\s+(\d{1,2})\s*час(?:ов|а)?\b", re.IGNORECASE)
_MERIDIAN_RE = re.compile(r"(?<!раз\s)\bв\s+(\d{1,2})\s*(утра|дня|вечера|ночи)\b", re.IGNORECASE)
_BARE_HOUR_RE = re.compile(
    r"(?<!раз\s)\bв\s+(\d{1,2})\b"
    r"(?!\s*[:.]\d)"
    r"(?!\s*(?:половин|четверт))"
    r"(?!\s+с\b)"
    r"(?!\s*(?:недел\w*|дн\w*|час\w*|минут\w*|месяц\w*|год\w*))",
    re.IGNORECASE,
)

_DAILY_RE = re.compile(
    r"\bежедневно\b|\bкаждый\s+(?:рабочий\s+|будний\s+)?день\b"
    r"|\bкаждое\s+утро(?:м)?\b|\bкаждый\s+вечер(?:ом)?\b",
    re.IGNORECASE,
)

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

_ABS_DATE_RE = re.compile(r"(?<!\d)(\d{1,2})\.(\d{1,2})\.(\d{4})(?!\d)")
_DAY_OF_MONTH_RE = re.compile(r"(?<!\d)(\d{1,2})\s*-?\s*го\s+числа\b", re.IGNORECASE)

_DURATION_RE = re.compile(r"^через\s+\d", re.IGNORECASE)
_THROUGH_RE = re.compile(
    r"через\s+(?:(\d+)\s*)?(минут\w*|час\w*|дн\w*|недел\w*|полчаса|сутки|месяц\w*|год\w*)",
    re.IGNORECASE,
)
_REMINDER_HINT_RE = re.compile(
    r"напомни\s+за|напомнить\s+за|за\s+\d+\s*(?:минут\w*|час\w*|дн\w*|недел\w*)\s+до",
    re.IGNORECASE,
)
_OFFSET_PHRASE_RE = re.compile(
    r"за\s+(?:(\d+)\s*)?(минут\w*|час\w*|дн\w*|недел\w*|полчаса|сутки)",
    re.IGNORECASE,
)
_DATE_MARKER_RE = re.compile(
    r"сегодня|вчера|завтра|послезавтра|через|"
    r"понедельник|вторник|сред[аеу]|четверг|пятниц|суббот|воскресень|"
    r"январ|феврал|март|апрел|ма[йя]|июн|июл|август|сентябр|октябр|ноябр|декабр|"
    r"\d+\s*(?:день\w*|дн\w*|недел\w*|месяц\w*|мес\w*|год\w*|час\w*|мин\w*)",
    re.IGNORECASE,
)

KIND_DURATION = "duration"
KIND_RHYTHM = "rhythm"
KIND_ABSOLUTE = "absolute"
KIND_RELATIVE = "relative"
KIND_TIME = "time"
KIND_NONE = "none"
TRUSTED_KINDS = frozenset({KIND_DURATION, KIND_RHYTHM, KIND_ABSOLUTE, KIND_RELATIVE})


@dataclass(frozen=True)
class ParsedDateTime:
    """Parsing a reply into the event's date/time.

    dt — the event moment (aware UTC), or None if the reply has no date.
    has_date — whether a specific day was named: «на 14:30» is time only,
    «на пятницу в 14:30» names the day. Editing a Series without a named day
    keeps its rhythm.
    phrase — the substring of the reply the moment was taken from (for parsing and logs).
    """

    dt: datetime | None
    has_date: bool
    phrase: str | None = None


@dataclass(frozen=True)
class DateParts:
    """Date and time separately — the pieces the event moment is assembled from.

    day — the named day, clock — the named time of day; has_date/has_time —
    whether they were named in the reply (time may be inferred rather than said).
    kind — what the code parsed: duration | rhythm | absolute | relative | time | none.
    A parse of a kind in TRUSTED_KINDS is wholly correct; time/none — the day is unknown.
    """

    day: date | None = None
    clock: time | None = None
    has_date: bool = False
    has_time: bool = False
    phrase: str | None = None
    kind: str = KIND_NONE


def _plural(n: int, one: str, few: str, many: str) -> str:
    if n % 10 == 1 and n % 100 != 11:
        return one
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return few
    return many


def duration_minutes(text: str) -> int | None:
    """«через 30 минут» → 30: this is the EVENT TIME, not a Reminder offset.

    In words too: «через полчаса» → 30, «через час» → 60, «через сутки» → 1440.
    """
    m = _THROUGH_RE.search(text)
    if m is None:
        return None
    count = int(m.group(1)) if m.group(1) else 1
    unit = m.group(2).lower()
    if unit.startswith("минут"):
        return count
    if unit.startswith("час"):
        return count * 60
    if unit.startswith("дн"):
        return count * 1440
    if unit.startswith("недел"):
        return count * 7 * 1440
    if unit.startswith("полчаса"):
        return 30
    if unit.startswith("сутки"):
        return 1440
    if unit.startswith("месяц"):
        return count * 30 * 1440
    if unit.startswith("год"):
        return count * 365 * 1440
    return None


def explicit_offset_minutes(text: str) -> int | None:
    """Reminder offset parsed from the reply by code.

    «напомни за 30 минут» → 30, «за час до» → 60, «за полчаса» → 30.
    A number spelled out in words («за два часа») is not parsed — the LLM can do that.
    """
    for m in _OFFSET_PHRASE_RE.finditer(text):
        count = int(m.group(1)) if m.group(1) else 1
        unit = m.group(2).lower()
        if unit.startswith("минут"):
            return count
        if unit.startswith("час"):
            return count * 60
        if unit.startswith("дн"):
            return count * 1440
        if unit.startswith("недел"):
            return count * 7 * 1440
        if unit.startswith("полчаса"):
            return 30
        if unit.startswith("сутки"):
            return 1440
    return None


def sanitize_offset(message: str, offset: int | None) -> int | None:
    """Reminder offset from the LLM parse — sanitized against substitution.

    «через 30 минут» is the event time; there is no offset in the reply, so the
    reminder must not be spaced away from the event (we don't let «через» and
    «за» be confused). An explicit «напомни за N» is an offset and is left untouched.
    """
    if offset is None or offset <= 0:
        return offset
    if _REMINDER_HINT_RE.search(message):
        return offset
    if duration_minutes(message) is not None:
        return None
    return offset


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


def _day_of_month_anchor(text: str, base: datetime) -> tuple[datetime, str] | None:
    """«1-го числа в 12:00» — the nearest future 1st of the month."""
    m = _DAY_OF_MONTH_RE.search(text)
    if m is None:
        return None
    day = int(m.group(1))
    if day < 1 or day > 31:
        return None
    clock = _clock_in(text)
    hour, minute = clock if clock is not None else (0, 0)
    try:
        candidate_day = base.replace(day=day, hour=hour, minute=minute, second=0, microsecond=0)
    except ValueError:
        return None
    if candidate_day <= base:
        if base.month == 12:
            candidate = candidate_day.replace(year=base.year + 1, month=1)
        else:
            try:
                candidate = candidate_day.replace(month=base.month + 1)
            except ValueError:
                return None
    else:
        candidate = candidate_day
    try:
        anchor = candidate
    except ValueError:
        return None
    return _to_utc(anchor), m.group(0)


def _absolute_datetime(text: str) -> tuple[datetime, str] | None:
    """«01.10.2026 [в] 14:00» — a date in the bot's format, without dateparser interpretation."""
    m = _ABS_DATE_RE.search(text)
    if m is None:
        return None
    day, month, year = (int(g) for g in m.groups())
    clock = _CLOCK_ANY_RE.search(text)
    hour, minute = (int(clock.group(1)), int(clock.group(2))) if clock else (0, 0)
    try:
        naive = datetime(year, month, day, hour, minute)
    except ValueError:
        return None
    return naive.replace(tzinfo=get_localzone()).astimezone(UTC), m.group(0)


def _clock_in(text: str) -> tuple[int, int] | None:
    """Hours and minutes from the reply — like «13:00»."""
    m = _CLOCK_ANY_RE.search(text)
    if m is not None:
        return int(m.group(1)), int(m.group(2))
    h = _BARE_HOUR_RE.search(text)
    if h is not None:
        return int(h.group(1)), 0
    return None


def _weekday_anchor(base: datetime, weekday: int, hour: int, minute: int) -> datetime:
    """The nearest moment on this weekday: today if the time hasn't passed, otherwise in a week."""
    days_ahead = (weekday - base.weekday()) % 7
    candidate = base.replace(hour=hour, minute=minute, second=0, microsecond=0)
    candidate += timedelta(days=days_ahead)
    if candidate < base:
        candidate += timedelta(days=7)
    return candidate


def _plural_weekday_anchor(text: str, base: datetime) -> tuple[datetime, str] | None:
    """«по понедельникам в 13:00» — the nearest Monday at 13:00, not «сегодня»."""
    m = _WEEKDAY_PLURAL_RE.search(text)
    if m is None:
        return None
    word = (m.group(1) or m.group(2)).lower()
    clock = _clock_in(text)
    hour, minute = clock if clock is not None else (0, 0)
    anchor = _weekday_anchor(base, _WEEKDAY_INDEX[word], hour, minute)
    return _to_utc(anchor), m.group(0)


def _classify_phrase(phrase: str) -> str:
    """What the found phrase parsed as: a duration, a date, or time only."""
    text = phrase.strip()
    if _DURATION_RE.match(text):
        return KIND_DURATION
    if _DATE_MARKER_RE.search(text):
        return KIND_RELATIVE
    return KIND_TIME


def parse_date_parts(text: str, now: datetime | None = None) -> DateParts:
    """Parse date/time with code — indicating what can be trusted.

    Returns the parts (day, time) and the parse kind: duration/rhythm/absolute/relative
    are wholly correct, time/none — the day is unknown and the LLM will refine it.
    """
    normalized = _normalize_times(text)
    base = _local_naive_base(now)

    absolute = _absolute_datetime(normalized)
    if absolute is not None:
        dt, phrase = absolute
        local = dt.astimezone(get_localzone())
        clock = _clock_in(normalized)
        return DateParts(
            day=local.date(),
            clock=time(clock[0], clock[1]) if clock else time(0, 0),
            has_date=True,
            has_time=clock is not None,
            phrase=phrase,
            kind=KIND_ABSOLUTE,
        )

    dom = _day_of_month_anchor(normalized, base)
    if dom is not None:
        dt, phrase = dom
        local = dt.astimezone(get_localzone())
        clock = _clock_in(normalized)
        return DateParts(
            day=local.date(),
            clock=time(clock[0], clock[1]) if clock else time(0, 0),
            has_date=True,
            has_time=clock is not None,
            phrase=phrase,
            kind=KIND_RELATIVE,
        )

    plural = _plural_weekday_anchor(normalized, base)
    if plural is not None:
        dt, phrase = plural
        local = dt.astimezone(get_localzone())
        clock = _clock_in(normalized)
        return DateParts(
            day=local.date(),
            clock=time(clock[0], clock[1]) if clock else time(0, 0),
            has_date=True,
            has_time=clock is not None,
            phrase=phrase,
            kind=KIND_RHYTHM,
        )

    daily = _DAILY_RE.search(normalized)
    if daily is not None:
        clock = _clock_in(normalized)
        if clock is None:
            return DateParts(phrase=daily.group(0), kind=KIND_RHYTHM)
        return DateParts(
            clock=time(clock[0], clock[1]),
            has_time=True,
            phrase=daily.group(0),
            kind=KIND_RHYTHM,
        )

    through = _THROUGH_RE.search(normalized)
    if through is not None:
        minutes = duration_minutes(normalized)
        if minutes is not None:
            target = base + timedelta(minutes=minutes)
            clock = _clock_in(normalized)
            return DateParts(
                day=target.date(),
                clock=time(clock[0], clock[1]) if clock else target.time(),
                has_date=True,
                has_time=clock is not None,
                phrase=through.group(0),
                kind=KIND_DURATION,
            )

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
        clock = _clock_in(normalized)
        if clock is not None:
            return DateParts(
                clock=time(clock[0], clock[1]),
                has_time=True,
                kind=KIND_TIME,
            )
        return DateParts(kind=KIND_NONE)
    mtext, mdt = chosen
    kind = _classify_phrase(mtext)
    clock = _clock_in(mtext)
    local = mdt.replace(tzinfo=get_localzone()) if mdt.tzinfo is None else mdt
    if kind == KIND_TIME:
        return DateParts(
            clock=time(clock[0], clock[1]) if clock else None,
            has_time=clock is not None,
            phrase=mtext,
            kind=KIND_TIME,
        )
    return DateParts(
        day=local.date(),
        clock=time(clock[0], clock[1]) if clock else local.time(),
        has_date=True,
        has_time=clock is not None,
        phrase=mtext,
        kind=kind,
    )


def compose(parts: DateParts, now: datetime | None = None) -> ParsedDateTime:
    """Event moment from parsed parts: day+time, day only, time only.

    Time only — the nearest future moment with that time of day: today
    if the time hasn't passed, otherwise tomorrow.
    """
    current = now if now is not None else datetime.now(UTC)
    local_tz = get_localzone()
    base = current.astimezone(local_tz)
    base_naive = base.replace(tzinfo=None)
    if parts.has_date and parts.day is not None:
        clock = parts.clock or time(0, 0)
        naive = datetime.combine(parts.day, clock)
        return ParsedDateTime(
            naive.replace(tzinfo=local_tz).astimezone(UTC), True, parts.phrase
        )
    if parts.has_time and parts.clock is not None:
        naive = datetime.combine(base.date(), parts.clock)
        if naive <= base_naive:
            naive += timedelta(days=1)
        return ParsedDateTime(
            naive.replace(tzinfo=local_tz).astimezone(UTC), False, parts.phrase
        )
    return ParsedDateTime(None, False, parts.phrase)


def parse_event_datetime(text: str, now: datetime | None = None) -> ParsedDateTime:
    """The EVENT's date/time from the reply — a deterministic layer, not the LLM.

    dateparser (ru) + RELATIVE_BASE=now: «завтра», «через 2 дня», «в пятницу».
    The absolute date «01.10.2026» is parsed by code — dateparser loses the day.
    Dateless rhythms («каждый день», «по понедельникам») are parsed by code too:
    dateparser doesn't understand them, and the Series anchor is taken from the date.
    """
    return compose(parse_date_parts(text, now), now)


def extract_event_datetime(text: str, now: datetime | None = None) -> datetime | None:
    """The EVENT's date/time from the reply — a deterministic layer, not the LLM.

    Returns aware UTC or None if there is no event date (offsets alone don't count).
    If you need the fact of whether "a day was named", use parse_event_datetime.
    """
    return parse_event_datetime(text, now).dt
