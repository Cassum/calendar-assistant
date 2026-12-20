from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta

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
# время в любом месте реплики — к абсолютной дате
_CLOCK_ANY_RE = re.compile(r"\b(\d{1,2}):(\d{2})\b")

# «в 14 часов» — время, а не длительность: dateparser иначе даёт «база +14ч».
# «раз в N …» — частота серии, а не час: без (?<!раз\s) фраза «раз в 2 часа»
# переписывается в «раз в 02:00» и ломает разбор
_CLOCK_RE = re.compile(r"(?<!раз\s)\bв\s+(\d{1,2})\s*час(?:ов|а)?\b", re.IGNORECASE)
# «в 10 утра» / «в 9 вечера» — час в HH:00, вечер/ночь со сдвигом на 12
_MERIDIAN_RE = re.compile(r"(?<!раз\s)\bв\s+(\d{1,2})\s*(утра|дня|вечера|ночи)\b", re.IGNORECASE)
# «в 11» — час без минут и без «часов»: в «ежедневно в 11» это единственный
# признак времени, а dateparser такие фразы не разбирает. «в 22.10» — дата,
# а не 22:00; «в 3 с половиной» — точное время, его разбирает LLM;
# «в 2 недели» («раз в 2 недели») — частота серии, а не 02:00
_BARE_HOUR_RE = re.compile(
    r"(?<!раз\s)\bв\s+(\d{1,2})\b"
    r"(?!\s*[:.]\d)"
    r"(?!\s*(?:половин|четверт))"
    r"(?!\s+с\b)"
    r"(?!\s*(?:недел\w*|дн\w*|час\w*|минут\w*|месяц\w*|год\w*))",
    re.IGNORECASE,
)

# «каждый день» / «ежедневно» / «каждое утро» — ритм, а не дата: dateparser
# такую фразу не понимает вовсе (и время рядом теряет), поэтому якорь
# собираем сами
_DAILY_RE = re.compile(
    r"\bежедневно\b|\bкаждый\s+(?:рабочий\s+|будний\s+)?день\b"
    r"|\bкаждое\s+утро(?:м)?\b|\bкаждый\s+вечер(?:ом)?\b",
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

# «01.10.2026» — формат, которым бот сам печатает события (strftime %d.%m.%Y):
# dateparser в strategy=split видит только год и подставляет дату RELATIVE_BASE
_ABS_DATE_RE = re.compile(r"(?<!\d)(\d{1,2})\.(\d{1,2})\.(\d{4})(?!\d)")
# «1-го числа», «1 числа» — день месяца в будущем
_DAY_OF_MONTH_RE = re.compile(r"(?<!\d)(\d{1,2})\s*-?\s*го\s+числа\b", re.IGNORECASE)

# «через N …» — длительность: время СОБЫТИЯ относительно «сейчас»
_DURATION_RE = re.compile(r"^через\s+\d", re.IGNORECASE)
# «через 30 минут» / «через 2 часа» / «через полчаса» — та же длительность, но
# в записи реплики: это ВРЕМЯ СОБЫТИЯ, а не сдвиг Напоминания
_THROUGH_RE = re.compile(
    r"через\s+(?:(\d+)\s*)?(минут\w*|час\w*|дн\w*|недел\w*|полчаса|сутки|месяц\w*|год\w*)",
    re.IGNORECASE,
)
# явная просьба о напоминании — такой сдвиг сдвигом и остаётся
_REMINDER_HINT_RE = re.compile(
    r"напомни\s+за|напомнить\s+за|за\s+\d+\s*(?:минут\w*|час\w*|дн\w*|недел\w*)\s+до",
    re.IGNORECASE,
)
# сдвиг Напоминания словами реплики: «напомни за 30 минут», «за час до», «за полчаса»
_OFFSET_PHRASE_RE = re.compile(
    r"за\s+(?:(\d+)\s*)?(минут\w*|час\w*|дн\w*|недел\w*|полчаса|сутки)",
    re.IGNORECASE,
)
# в разобранной фразе есть настоящая дата — слово дня, месяца, «через» или
# отсчёт («2 дня», «3 недели»): без маркера dateparser находит обрывки вроде
# «10 в 15:00» из «22.10 в 15:00» (день «22.» он проглатывает, остаётся
# «10 в 15:00» — это уже не дата)
_DATE_MARKER_RE = re.compile(
    r"сегодня|вчера|завтра|послезавтра|через|"
    r"понедельник|вторник|сред[аеу]|четверг|пятниц|суббот|воскресень|"
    r"январ|феврал|март|апрел|ма[йя]|июн|июл|август|сентябр|октябр|ноябр|декабр|"
    r"\d+\s*(?:день\w*|дн\w*|недел\w*|месяц\w*|мес\w*|год\w*|час\w*|мин\w*)",
    re.IGNORECASE,
)

# что разобрал код: duration/rhythm/absolute/relative — верим целиком,
# time/none — день неизвестен, его уточняет LLM
KIND_DURATION = "duration"
KIND_RHYTHM = "rhythm"
KIND_ABSOLUTE = "absolute"
KIND_RELATIVE = "relative"
KIND_TIME = "time"
KIND_NONE = "none"
TRUSTED_KINDS = frozenset({KIND_DURATION, KIND_RHYTHM, KIND_ABSOLUTE, KIND_RELATIVE})


@dataclass(frozen=True)
class ParsedDateTime:
    """Разбор реплики на дату/время события.

    dt — момент события (aware UTC) либо None, если даты в реплике нет.
    has_date — назван ли конкретный день: «на 14:30» — только время, «на пятницу
    в 14:30» — день назван. Правка Серии без названного дня сохраняет её ритм.
    phrase — подстрока реплики, из которой взят момент (для разбора и логов).
    """

    dt: datetime | None
    has_date: bool
    phrase: str | None = None


@dataclass(frozen=True)
class DateParts:
    """Дата и время по отдельности — из чего собирается момент события.

    day — названный день, clock — названное время суток; has_date/has_time —
    названы ли они по реплике (время может быть выведено, а не сказано).
    kind — что разобрал код: duration | rhythm | absolute | relative | time | none.
    Разбор kind'а из TRUSTED_KINDS верен целиком, time/none — день неизвестен.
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
    """«через 30 минут» → 30: это ВРЕМЯ СОБЫТИЯ, а не сдвиг Напоминания.

    Словами тоже: «через полчаса» → 30, «через час» → 60, «через сутки» → 1440.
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
    """Сдвиг Напоминания из реплики, разобранный кодом.

    «напомни за 30 минут» → 30, «за час до» → 60, «за полчаса» → 30.
    Число прописью («за два часа») не разбираем — это умеет LLM.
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
    """Сдвиг Напоминания из разбора LLM — с очисткой от подмены.

    «через 30 минут» — время события; сдвига в реплике нет, значит и напоминание
    не должно отстоять от события (спутать «через» и «за» не даём). Явное
    «напомни за N» — сдвиг, его не трогаем.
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
    """«1-го числа в 12:00» — ближайший будущий 1-й день месяца."""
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
    return naive.replace(tzinfo=get_localzone()).astimezone(UTC), m.group(0)


def _clock_in(text: str) -> tuple[int, int] | None:
    """Часы и минуты из реплики — как «13:00»."""
    m = _CLOCK_ANY_RE.search(text)
    if m is not None:
        return int(m.group(1)), int(m.group(2))
    h = _BARE_HOUR_RE.search(text)
    if h is not None:
        return int(h.group(1)), 0
    return None


def _weekday_anchor(base: datetime, weekday: int, hour: int, minute: int) -> datetime:
    """Ближайший момент в этом дне недели: сегодня, если время не прошло, иначе через неделю."""
    days_ahead = (weekday - base.weekday()) % 7
    candidate = base.replace(hour=hour, minute=minute, second=0, microsecond=0)
    candidate += timedelta(days=days_ahead)
    if candidate < base:
        candidate += timedelta(days=7)
    return candidate


def _plural_weekday_anchor(text: str, base: datetime) -> tuple[datetime, str] | None:
    """«по понедельникам в 13:00» — ближайший понедельник в 13:00, а не «сегодня»."""
    m = _WEEKDAY_PLURAL_RE.search(text)
    if m is None:
        return None
    word = (m.group(1) or m.group(2)).lower()
    clock = _clock_in(text)
    hour, minute = clock if clock is not None else (0, 0)
    anchor = _weekday_anchor(base, _WEEKDAY_INDEX[word], hour, minute)
    return _to_utc(anchor), m.group(0)


def _classify_phrase(phrase: str) -> str:
    """Что разобрала найденная фраза: длительность, дату или только время."""
    text = phrase.strip()
    if _DURATION_RE.match(text):
        return KIND_DURATION
    if _DATE_MARKER_RE.search(text):
        return KIND_RELATIVE
    return KIND_TIME


def parse_date_parts(text: str, now: datetime | None = None) -> DateParts:
    """Разбор даты/времени кодом — с указанием, чему можно верить.

    Отдаёт части (день, время) и kind разбора: duration/rhythm/absolute/relative
    разобраны верно целиком, time/none — день неизвестен, его уточнит LLM.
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
            # «таблетки в 11» — день не назван, время есть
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
        # день не разобрался (или фраза — обрывок вроде «10 в 15:00»):
        # время знаем, день — нет. Времени нет — не выдаём за время
        # текущий момент: время уточнит LLM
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
    """Момент события из разобранных частей: день+время, только день, только время.

    Только время — ближайший будущий момент с этим временем суток: сегодня,
    если время не прошло, иначе завтра.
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
    """Дата/время СОБЫТИЯ из реплики — детерминированный слой, не LLM.

    dateparser (ru) + RELATIVE_BASE=now: «завтра», «через 2 дня», «в пятницу».
    Абсолютная дата «01.10.2026» разбирается кодом — dateparser теряет день.
    Ритмы без даты («каждый день», «по понедельникам») разбираются кодом тоже:
    dateparser их не понимает, а якорь Серии берётся именно из даты.
    """
    return compose(parse_date_parts(text, now), now)


def extract_event_datetime(text: str, now: datetime | None = None) -> datetime | None:
    """Дата/время СОБЫТИЯ из реплики — детерминированный слой, не LLM.

    Возвращает aware UTC или None, если даты события нет (одни сдвиги не в счёт).
    Нужен ли факт «день назван» — бери parse_event_datetime.
    """
    return parse_event_datetime(text, now).dt
