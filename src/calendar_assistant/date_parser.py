"""Разбор даты/времени реплики — отдельный шов со сменной реализацией.

Слой кода (dates.py) разбирает то, что умеет: ритмы («каждый понедельник»),
относительные даты («завтра», «в пятницу»), длительности («через 10 минут») и
формат бота («01.10.2026»). Всё остальное («22.10», «5 ноября в 15:00») код
не понимает — там нужен отдельный вызов LLM с единообразной структурой ответа.

Ответ LLM проверяем на опору: названная дата должна быть в самой реплике,
иначе она выдумана и не используется.
"""

from __future__ import annotations

import re
from datetime import UTC, date, datetime, time
from typing import Protocol

from tzlocal import get_localzone

from calendar_assistant.dates import (
    TRUSTED_KINDS,
    DateParts,
    ParsedDateTime,
    compose,
    parse_date_parts,
)
from calendar_assistant.llm import JsonCompleter
from calendar_assistant.logs import get_logger

log = get_logger(__name__)

# разбор, сделанный LLM
KIND_LLM = "llm"
# код и LLM вместе: день от LLM, время — где названо
KIND_MERGED = "merged"

DATE_SCHEMA: dict = {
    "name": "event_datetime",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "date": {"type": ["string", "null"]},
            "time": {"type": ["string", "null"]},
            "has_date": {"type": "boolean"},
            "has_time": {"type": "boolean"},
            "phrase": {"type": ["string", "null"]},
        },
        "required": ["date", "time", "has_date", "has_time", "phrase"],
        "additionalProperties": False,
    },
}

DATE_SYSTEM = (
    "Ты разбираешь дату и время из сообщения пользователя Telegram-бота календаря.\n"
    "Верни JSON:\n"
    "- date: названный день в формате YYYY-MM-DD («завтра», «в пятницу», «22.10», "
    "«5 ноября», «через 2 дня»); null, если день не назван;\n"
    "- time: время суток в формате HH:MM («в 15:00», «в 3 часа», «15:15», «в 11»); "
    "null, если время не названо;\n"
    "- has_date: true, если день назван; иначе false;\n"
    "- has_time: true, если время названо; иначе false;\n"
    "- phrase: точная подстрока сообщения, из которой взяты дата и время "
    "(«22.10 в 15:00», «завтра»); null, если даты в сообщении нет.\n"
    "Правила:\n"
    "- «через N минут/часов/дней» — это ВРЕМЯ СОБЫТИЯ относительно «сейчас»;\n"
    "- «за N минут» в «напомни за N минут» — это сдвиг НАПОМИНАНИЯ, а не дата: "
    "date=null, has_time=false;\n"
    "- ритм («каждый понедельник», «ежедневно», «по понедельникам», «каждое утро») — "
    "конкретный день не назван: date=null, has_date=false;\n"
    "- время названо словами по-русски — это время суток: «в полодиннадцатого» → "
    "10:30, «в половине одиннадцатого» → 10:30, «в половине третьего» → 02:30, "
    "«в без четверти пять» → 04:45;\n"
    "- «каждое утро в 9» — время 09:00, а конкретный день не назван: date=null, "
    "has_date=false;\n"
    "- назван только день, без времени — time=null, has_time=false;\n"
    "- «сейчас» — не дата."
)

_WEEKDAY_NAMES = (
    "понедельник",
    "вторник",
    "среда",
    "четверг",
    "пятница",
    "суббота",
    "воскресенье",
)

_DAY_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")
_CLOCK_RE = re.compile(r"^(\d{1,2}):(\d{2})$")


class DateParser(Protocol):
    """Шов разбора даты/времени реплики: код, LLM или гибрид."""

    async def parse(self, message: str, now: datetime | None = None) -> ParsedDateTime: ...


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _parse_day(value: object) -> date | None:
    if not isinstance(value, str):
        return None
    m = _DAY_RE.match(value.strip())
    if m is None:
        return None
    try:
        return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    except ValueError:
        return None


def _parse_clock(value: object) -> time | None:
    if not isinstance(value, str):
        return None
    m = _CLOCK_RE.match(value.strip())
    if m is None:
        return None
    hour, minute = int(m.group(1)), int(m.group(2))
    if hour > 23 or minute > 59:
        return None
    return time(hour, minute)


def _grounded(phrase: str | None, message: str) -> bool:
    """Опора на текст: названная дата есть в реплике, а не придумана LLM.

    Совпадение по подстроке; если LLM переписала формат («22 октября» вместо
    «22.10»), сверяем числа: все числа фразы должны встречаться в реплике.
    """
    if not phrase:
        return False
    norm = _norm(phrase)
    text = _norm(message)
    if norm in text:
        return True
    numbers = re.findall(r"\d+", norm)
    if not numbers:
        return False
    return all(n in re.findall(r"\d+", text) for n in numbers)


def _parts_from_json(data: object, message: str) -> DateParts | None:
    """Ответ LLM в части даты/времени; не из реплики — не верим."""
    if not isinstance(data, dict):
        return None
    day = _parse_day(data.get("date"))
    clock = _parse_clock(data.get("time"))
    has_date = bool(data.get("has_date"))
    has_time = bool(data.get("has_time"))
    phrase = str(data["phrase"]).strip() if data.get("phrase") else None
    if has_date and day is None:
        return None
    if has_time and clock is None:
        return None
    if (has_date or has_time) and not _grounded(phrase, message):
        return None
    return DateParts(
        day=day,
        clock=clock,
        has_date=has_date,
        has_time=has_time,
        phrase=phrase,
        kind=KIND_LLM,
    )


def _merge(det: DateParts, llm: DateParts) -> DateParts:
    """День берём у LLM там, где код его не разобрал; время — где оно названо."""
    day = llm.day if llm.has_date and llm.day is not None else None
    clock = det.clock if det.has_time else llm.clock
    return DateParts(
        day=day,
        clock=clock,
        has_date=day is not None,
        has_time=clock is not None,
        phrase=llm.phrase or det.phrase,
        kind=KIND_MERGED,
    )


class CodeDateParser:
    """Разбор даты кодом: dateparser + правила (dates.py), без LLM."""

    async def parse(self, message: str, now: datetime | None = None) -> ParsedDateTime:
        return compose(parse_date_parts(message, now), now)


class LlmDateParser:
    """Разбор даты отдельным вызовом LLM: единая структура ответа + опора на текст."""

    def __init__(self, completer: JsonCompleter):
        self._completer = completer

    async def parts(
        self, message: str, now: datetime | None = None
    ) -> DateParts | None:
        """Части даты/времени из LLM; None — ответа нет или он не из реплики."""
        current = now if now is not None else datetime.now(UTC)
        local = current.astimezone(get_localzone())
        user = (
            f"Сейчас: {local.strftime('%Y-%m-%d %H:%M')} "
            f"({_WEEKDAY_NAMES[local.weekday()]})\n"
            f"Сообщение пользователя: {message}"
        )
        try:
            data = await self._completer.complete_json(
                system=DATE_SYSTEM, user=user, schema=DATE_SCHEMA
            )
        except Exception as e:
            log.warning("dates.llm_error", error=str(e))
            return None
        parts = _parts_from_json(data, message)
        if parts is None:
            log.info("dates.llm_ungrounded")
        else:
            log.info(
                "dates.llm_parsed",
                day=str(parts.day) if parts.day else None,
                clock=str(parts.clock) if parts.clock else None,
                phrase=parts.phrase,
            )
        return parts

    async def parse(self, message: str, now: datetime | None = None) -> ParsedDateTime:
        parts = await self.parts(message, now)
        if parts is None:
            return ParsedDateTime(None, False)
        return compose(parts, now)


class HybridDateParser:
    """Код разбирает то, что умеет; остаток (незнакомые форматы дат) — LLM.

    Кодовые разборы из TRUSTED_KINDS (ритмы, относительные даты, длительности,
    формат бота) верны целиком — LLM их не переспрашивает. Когда код разобрал
    только время или ничего, день и время уточняет LLM; если её ответ не
    держится за текст реплики, остаётся то, что разобрал код.
    """

    def __init__(self, code: CodeDateParser, llm: LlmDateParser):
        self._code = code
        self._llm = llm

    async def parse(self, message: str, now: datetime | None = None) -> ParsedDateTime:
        det = parse_date_parts(message, now)
        if det.kind in TRUSTED_KINDS:
            return compose(det, now)
        llm_parts = await self._llm.parts(message, now)
        if llm_parts is None:
            return compose(det, now)
        return compose(_merge(det, llm_parts), now)


def make_date_parser(cfg, completer: JsonCompleter) -> DateParser:
    """Выбор реализации разбора даты по конфигу (код / LLM / гибрид)."""
    layer = cfg.dates.layer
    if layer == "code":
        return CodeDateParser()
    llm = LlmDateParser(completer)
    if layer == "llm":
        return llm
    return HybridDateParser(CodeDateParser(), llm)
